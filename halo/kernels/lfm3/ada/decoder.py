"""LFM3 decoder bindings for the packed single-GPU development workload."""

import sys
from functools import partial

import torch
from torch.nn.functional import linear
from torch.utils.checkpoint import checkpoint

from halo.kernels.lfm3 import tensor_fp8 as fp
from halo.kernels.lfm3.ada.matmul import half_projection
from halo.kernels.lfm3.ada.rms_norm import SavedNorm, lfm3_rms_norm
from halo.kernels.lfm3.ada.swiglu import PackedSwiGLU
from halo.kernels.lfm3.short_conv import install_short_conv
from halo.kernels.lfm3_rope import patch_lfm3_rotary


class Projection(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, attention, use_half):
        flat = x.reshape(-1, x.size(-1))
        rows, cols = fp.quantize(flat, row=attention, column=True)
        ctx.save_for_backward(*cols, w)
        ctx.shape = x.shape
        if attention:
            return fp.scaled_mm(rows, fp.quantize(w)[0]).view(*x.shape[:-1], w.size(0))
        return half_projection(x, w) if use_half else linear(x, w)

    @staticmethod
    def backward(ctx, dy):
        xt, scale, w = ctx.saved_tensors
        dr, dc = fp.quantize(dy.reshape(-1, w.size(0)), column=True)
        return fp.scaled_mm(dr, fp.backward_weight(w)).view(ctx.shape), fp.scaled_mm(dc, (xt, scale)), None, None


def _mlp(module, product_scale, derivative_scale, x):
    return PackedSwiGLU.apply(x, module.w1.weight, module.w3.weight, module.w2.weight, product_scale, derivative_scale)


def _projection(module, attention, use_half, x):
    return Projection.apply(x, module.weight, attention, use_half)


def _rms_norm(module, long_rows, x):
    if long_rows and x.shape[-2 if x.ndim < 4 else -3] > 8960:
        return SavedNorm.apply(x, module.weight, module.variance_epsilon)
    return lfm3_rms_norm(x, module.weight, module.variance_epsilon)


def _checkpoint_long(forward, index, total, *args, **kwargs):
    states = args[0] if args else kwargs["hidden_states"]
    length = states.numel() // states.shape[-1]
    count = 0 if length <= 11264 else (total + 2) // 3 if length <= 12288 else total
    if torch.is_grad_enabled() and (index + 1) * count // total != index * count // total:
        return checkpoint(forward, *args, use_reentrant=False, **kwargs)
    return forward(*args, **kwargs)


def configure_decoder(model, lengths, *, split):
    if model.config.model_type != "lfm3" or torch.cuda.get_device_capability() not in {(8, 9), (12, 0)}:
        raise ValueError("The packed decoder requires LFM3 on SM89 or SM120")
    lengths = sorted(set(lengths))
    if not lengths or any(n % 128 for n in lengths):
        raise ValueError("Warmup requires the complete set of aligned subrow lengths")
    patch_lfm3_rotary(sys.modules[type(model).__module__], upcast=True)
    install_short_conv(model, lengths[0], additional_lengths=lengths[1:])
    w = model.lm_head.weight
    prod = w.new_tensor([0.25], dtype=torch.float32)
    deriv = w.new_tensor([8.0], dtype=torch.float32)
    groups = [[], []]
    for layer in model.model.layers:
        module = layer.feed_forward
        module.forward = partial(_mlp, module, prod, deriv)
        attention = layer.is_attention_layer
        sublayer = layer.self_attn if attention else layer.conv
        groups[int(attention)].append(sublayer)
        for name in ("q_proj", "o_proj") if attention else ("in_proj", "out_proj"):
            linear = getattr(sublayer, name)
            linear.forward = partial(_projection, linear, attention, split)
    if split:
        for group in groups:
            for index, module in enumerate(group):
                module.forward = partial(_checkpoint_long, module.forward, index, len(group))
    for module in model.modules():
        if type(module).__name__ == "Lfm3RMSNorm":
            module.forward = partial(_rms_norm, module, split)
