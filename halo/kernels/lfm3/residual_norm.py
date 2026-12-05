"""Packed LFM3 pre-normalization with the residual input gradient accumulated in the RMSNorm write."""

from functools import partial

import torch
import triton
import triton.language as tl
from liger_kernel.ops.utils import calculate_settings
from torch.autograd.function import once_differentiable

from halo.kernels.lfm3.ada.rms_norm import _rows


@triton.jit
def _residual_backward(DY, X, W, INV, SKIP, DX, DW, N: tl.constexpr, H: tl.constexpr, B: tl.constexpr):
    # Match the block ownership, affine reduction and conversion points of Liger 0.8.4's
    # Apache-2.0 _block_rms_norm_backward_kernel in its Llama casting mode.
    pid = tl.program_id(0)
    cols = tl.arange(0, H)
    weight = tl.load(W + cols).to(tl.float32)
    dw = tl.full((H,), 0.0, tl.float32)
    for start in range(pid * B, N, tl.num_programs(0) * B):
        rows = start + tl.arange(0, B)
        ix = rows[:, None] * H + cols[None, :]
        valid = rows < N
        dy = tl.load(DY + ix, valid[:, None], other=0.0)
        x = tl.load(X + ix, valid[:, None], other=0.0).to(tl.float32)
        inv = tl.load(INV + rows, valid, other=0.0)
        m = dy.to(tl.float32) * weight[None, :]
        dx = inv[:, None] * m
        dx += inv[:, None] * (-(1.0 / H) * (inv * inv * tl.sum(m * x, 1))[:, None] * x)
        skip = tl.load(SKIP + ix, valid[:, None], other=0.0).to(tl.float32)
        tl.store(DX + ix, dx.to(tl.bfloat16).to(tl.float32) + skip, valid[:, None])
        dw += tl.sum((dy * (x * inv[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
    tl.store(DW + pid * H + cols, dw)


class _ResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps):
        rows = x.numel() // x.size(-1)
        norm = torch.empty_like(x)
        inv = x.new_empty(rows, dtype=torch.float32)
        _rows[(rows // 8,)](x, weight, norm, inv, 2048, eps, 8, num_warps=8, enable_fp_fusion=False)
        ctx.save_for_backward(x, weight, inv)
        return x, norm

    @staticmethod
    @once_differentiable
    def backward(ctx, skip, dy):
        x, weight, inv = ctx.saved_tensors
        programs = torch.cuda.get_device_properties(x.device).multi_processor_count
        partial_dw = weight.new_empty((programs, 2048), dtype=torch.float32)
        dx = torch.empty_like(x)
        _, warps = calculate_settings(2048)
        _residual_backward[(programs,)](
            dy.contiguous(), x, weight, inv, skip.contiguous(), dx, partial_dw, inv.numel(), 2048, 4, num_warps=warps
        )
        return dx, partial_dw.sum(0).to(weight.dtype), None


def _pair(x, norm):
    if not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Packed LFM3 residual normalization requires contiguous BF16 hidden states")
    return _ResidualNorm.apply(x, norm.weight, norm.variance_epsilon)


def _decoder(
    layer,
    original,
    tokens,
    hidden_states,
    position_embeddings=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    seq_idx=None,
    **kwargs,
):
    if not layer.training or not torch.is_grad_enabled() or past_key_values is not None:
        return original(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            seq_idx=seq_idx,
            **kwargs,
        )
    if hidden_states.shape != (1, tokens, 2048):
        raise ValueError("Packed LFM3 residual normalization requires its warmed training shape")
    residual, normalized = _pair(hidden_states, layer.operator_norm)
    if layer.is_attention_layer:
        output, _ = layer.self_attn(
            hidden_states=normalized,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            **kwargs,
        )
    else:
        output = layer.conv(
            hidden_states=normalized, past_key_values=past_key_values, attention_mask=attention_mask, seq_idx=seq_idx
        )
    if layer.use_sandwich_norm:
        output = layer.post_operator_norm(output)
    residual, normalized = _pair(output + residual, layer.ffn_norm)
    output = layer.feed_forward(normalized)
    if layer.use_sandwich_norm:
        output = layer.post_ffn_norm(output)
    return residual + output


def install_residual_norm(model, tokens):
    """Join each residual to the normalized output at the two decoder branch points."""
    if tokens <= 0 or tokens % 8 or not model.model.layers:
        raise ValueError("Packed LFM3 residual normalization requires decoder layers and a pack divisible by eight")
    warmed = set()
    for module in model.model.layers:
        for norm in (module.operator_norm, module.ffn_norm):
            weight = norm.weight
            if (
                weight.shape != (2048,)
                or weight.dtype != torch.bfloat16
                or not weight.is_cuda
                or not weight.requires_grad
            ):
                raise ValueError("Packed LFM3 residual normalization requires a trainable width-2048 BF16 CUDA norm")
            if weight.device not in warmed:
                with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(weight.device):
                    x = weight.new_zeros((1, tokens, 2048), requires_grad=True)
                    skip, y = _pair(x, norm)
                    torch.autograd.grad((skip, y), (x, weight), (torch.ones_like(x), torch.ones_like(y)))
                warmed.add(weight.device)
        module.forward = partial(_decoder, module, module.forward, tokens)
