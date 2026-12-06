"""Opt-in SimplePT MLP precision modes for full-parameter, single-GPU LFM3 SFT."""

import logging
import os
from functools import partial

import torch
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F

from halo.kernels.bf16_swiglu import bf16_swiglu
from halo.kernels.lfm3.ada.swiglu import PackedSwiGLU, packed_swiglu_scales
from halo.kernels.lfm3.compact_mlp import compact_swiglu
from halo.kernels.lfm3.row_fp8 import forward_product, fp8_product, quantize_columns, quantize_rows
from halo.kernels.lfm3.tensor_fp8 import backward_weight, compress_bf16, expand_bf16, quantize, scaled_mm

_NVFP4_MODES = ("nvfp4-backward", "nvfp4-mlp")
_PACKED_MODES = ("packed-int4", *_NVFP4_MODES)
MODES = ("fp8-forward", "fp8-backward", "int8-gates", "compact-fp8", "compact-block", *_PACKED_MODES)


def configure_lfm3_matmul_workspace() -> None:
    """Give cuBLASLt 128 MiB per stream before the NVFP4 learner creates its first handle."""
    if any(
        key in os.environ
        for key in ("CUBLAS_WORKSPACE_CONFIG", "CUBLASLT_WORKSPACE_SIZE", "TORCH_CUBLASLT_UNIFIED_WORKSPACE")
    ):
        return
    os.environ["CUBLASLT_WORKSPACE_SIZE"] = "131072"  # PyTorch reads KiB.
    os.environ["TORCH_CUBLASLT_UNIFIED_WORKSPACE"] = "0"
    logging.getLogger(__name__).info("Configured a 128 MiB cuBLASLt workspace for LFM3 NVFP4 SFT")


class _RowFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, forward_fp8, *weights):
        ctx.save_for_backward(x, *weights)
        ctx.forward_fp8 = forward_fp8
        if forward_fp8:
            encoded = quantize_rows(x.reshape(-1, x.size(-1)).contiguous())
            return tuple(forward_product(encoded, quantize_rows(w)).reshape(*x.shape[:-1], w.size(0)) for w in weights)
        return tuple(F.linear(x, w) for w in weights)

    @staticmethod
    @once_differentiable
    def backward(ctx, *grads):
        x, *weights = ctx.saved_tensors
        flat = x.reshape(-1, x.size(-1))
        input_columns = None if ctx.forward_fp8 else quantize_columns(flat)
        dx = None
        weight_grads = []
        for grad, weight in zip(grads, weights, strict=True):
            grad = grad.reshape(-1, weight.size(0)).contiguous()
            if ctx.forward_fp8:
                update = grad @ weight
                dw = grad.T @ flat
            else:
                update = fp8_product(quantize_rows(grad), quantize_rows(weight.T.contiguous()))
                dw = fp8_product(quantize_columns(grad), input_columns)
            dx = update if dx is None else dx + update
            weight_grads.append(dw)
        return dx.reshape_as(x), None, *weight_grads


class _TensorFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        _, (columns, scale) = quantize(x.reshape(-1, x.size(-1)), row=False, column=True)
        ctx.save_for_backward(weight, columns, scale)
        ctx.input_shape = x.shape
        return F.linear(x, weight)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weight, columns, scale = ctx.saved_tensors
        rows, transposed = quantize(grad.reshape(-1, grad.size(-1)), column=True)
        dx = scaled_mm(rows, backward_weight(weight))
        return dx.reshape(ctx.input_shape), scaled_mm(transposed, (columns, scale))


def _projection_forward(module, tokens, x):
    if x.dtype != torch.bfloat16 or x.numel() // x.size(-1) != tokens:
        raise ValueError(f"compact-block expects a full packed batch with {tokens} BF16 tokens")
    return _TensorFP8Linear.apply(x, module.weight)


def _unpack_gate(saved):
    return expand_bf16(*saved)


def _forward(mlp, mode, tokens, retain, fused_gate_up, scales, x):
    if x.dtype != torch.bfloat16 or x.numel() // x.size(-1) != tokens:
        raise ValueError(f"{mode} expects a full packed batch with {tokens} BF16 tokens")
    if mode in _PACKED_MODES:
        return PackedSwiGLU.apply(
            x, mlp.w1.weight, mlp.w3.weight, mlp.w2.weight, *scales, mode in _NVFP4_MODES, fused_gate_up
        )
    if mode in ("compact-fp8", "compact-block"):
        return compact_swiglu(
            x, mlp.w1.weight, mlp.w3.weight, mlp.w2.weight, retain=retain, fused_gate_up=fused_gate_up
        )
    if mode == "int8-gates":
        gate, up = mlp.w1(x), mlp.w3(x)
        with torch.autograd.graph.saved_tensors_hooks(compress_bf16, _unpack_gate):
            product = bf16_swiglu(gate, up)
        return mlp.w2(product)
    use_fp8 = mode == "fp8-forward"
    gate, up = _RowFP8Linear.apply(x, use_fp8, mlp.w1.weight, mlp.w3.weight)
    (out,) = _RowFP8Linear.apply(bf16_swiglu(gate, up), use_fp8, mlp.w2.weight)
    return out


def install_mlp_precision(model, mode, tokens, *, retain_layers=None, fused_gate_up=False):
    """Bind existing MLPs without replacing parameters, and warm each distinct training shape."""
    if mode not in MODES or model.config.model_type != "lfm3":
        raise ValueError(f"LFM3 MLP precision requires an LFM3 model and a mode in {MODES}")
    if tokens <= 0 or tokens % 16:
        raise ValueError("LFM3 MLP precision requires packed token counts divisible by 16")
    warmed = set()
    layers = model.model.layers
    if not len(layers):
        raise ValueError("LFM3 MLP precision requires decoder layers")
    depth = len(layers)
    if retain_layers is not None and (mode not in ("compact-fp8", "compact-block") or not 0 <= retain_layers <= depth):
        raise ValueError(f"lfm3_retain_mlp_layers requires a compact precision mode and a count from 0 to {depth}")
    if fused_gate_up and mode not in ("compact-fp8", "compact-block", "nvfp4-backward"):
        raise ValueError("lfm3_fused_gate_up requires compact-fp8, compact-block or nvfp4-backward")
    count = depth if retain_layers is None else retain_layers
    for index, layer in enumerate(layers):
        mlp = layer.feed_forward
        projections = (mlp.w1, mlp.w3, mlp.w2)
        if any(
            type(p) is not nn.Linear
            or p.bias is not None
            or not p.weight.requires_grad
            or p.weight.dtype != torch.bfloat16
            or not p.weight.is_cuda
            or not p.weight.is_contiguous()
            for p in projections
        ):
            raise ValueError("LFM3 MLP precision requires trainable, bias-free BF16 CUDA linear projections")
        weight = mlp.w1.weight
        if torch.cuda.get_device_capability(weight.device) < (8, 9) or torch.version.hip:
            raise ValueError("LFM3 MLP precision requires NVIDIA SM89 or newer")
        width, hidden = weight.shape
        if width % 128 or hidden % 16:
            raise ValueError("LFM3 MLP precision requires intermediate width divisible by 128 and hidden width by 16")
        if fused_gate_up and (mlp.w3.weight.shape != weight.shape or mlp.w3.weight.device != weight.device):
            raise ValueError("lfm3_fused_gate_up requires matching gate and up weights on the same device")
        retain = (index + 1) * count // depth != index * count // depth
        scales = None
        if mode in _PACKED_MODES:
            if torch.cuda.get_device_capability(weight.device) != (12, 0) or tokens % 128 or hidden % 128:
                raise ValueError(f"{mode} requires SM120 and token and projection dimensions divisible by 128")
            scales = packed_swiglu_scales(weight, use_nvfp4=mode in _NVFP4_MODES)
        forward = partial(_forward, mlp, mode, tokens, retain, fused_gate_up, scales)
        _warm_and_bind(mlp, forward, weight, projections, tokens, warmed, retain=retain)
        quantized_conv = mode == "nvfp4-backward" and not hasattr(layer, "self_attn")
        if mode == "compact-block" or quantized_conv:
            if hasattr(layer, "self_attn"):
                operator = layer.self_attn
                names = ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")
            else:
                operator = layer.conv
                names = ("in_proj", "out_proj")
            for name in names:
                projection = getattr(operator, name)
                w = projection.weight
                if (
                    type(projection) is not nn.Linear
                    or projection.bias is not None
                    or w.device != weight.device
                    or w.dtype != weight.dtype
                    or not w.requires_grad
                    or not w.is_contiguous()
                    or any(dim % 16 for dim in w.shape)
                ):
                    raise ValueError(f"{mode} requires a trainable bias-free aligned BF16 linear for {name}")
                _warm_and_bind(
                    projection,
                    partial(_projection_forward, projection, tokens),
                    w,
                    (projection,),
                    tokens,
                    warmed,
                )


def _warm_and_bind(module, forward, weight, projections, tokens, warmed, *, retain=True):
    shape = (len(projections), weight.device, *weight.shape, retain)
    if shape not in warmed:
        with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(weight.device):
            x = weight.new_zeros((1, tokens, weight.size(1)), requires_grad=True)
            output = forward(x)
            torch.autograd.grad(output, (x, *(p.weight for p in projections)), torch.zeros_like(output))
        warmed.add(shape)
    module.forward = forward
