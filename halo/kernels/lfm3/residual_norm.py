"""Packed LFM3 pre-normalization with fused forward and backward residual accumulation."""

from functools import partial

import torch
import triton
import triton.language as tl
from liger_kernel.ops.utils import calculate_settings
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import rsqrt

from halo.kernels.lfm3.ada.rms_norm import _packed_norm_grad, _rows


@triton.jit
def _add_rows(A, B, W, SUM, Y, RSTD, H: tl.constexpr, EPS: tl.constexpr, ROWS: tl.constexpr):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, H)
    idx = rows[:, None] * H + c[None, :]
    summed = (tl.load(A + idx) + tl.load(B + idx)).to(tl.bfloat16)
    tl.store(SUM + idx, summed)
    values = summed.to(tl.float32)
    total = tl.sum(values * values, 1)
    scale = rsqrt(total / H + EPS)
    tl.store(RSTD + rows, scale)
    normalized = (values * scale[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, normalized * tl.load(W + c)[None, :].to(tl.float32))


@triton.jit
def _sandwich_add_rows(
    A,
    B,
    W_POST,
    W_NEXT,
    SUM,
    Y,
    RSTD_POST,
    RSTD_NEXT,
    H: tl.constexpr,
    EPS_POST: tl.constexpr,
    EPS_NEXT: tl.constexpr,
    ROWS: tl.constexpr,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    c = tl.arange(0, H)
    idx = rows[:, None] * H + c[None, :]
    a = tl.load(A + idx).to(tl.float32)
    inv_post = rsqrt(tl.sum(a * a, 1) / H + EPS_POST)
    tl.store(RSTD_POST + rows, inv_post)
    post_normed = (a * inv_post[:, None]).to(tl.bfloat16).to(tl.float32)
    post_out = (post_normed * tl.load(W_POST + c)[None, :].to(tl.float32)).to(tl.bfloat16)
    summed = (post_out + tl.load(B + idx)).to(tl.bfloat16)
    tl.store(SUM + idx, summed)
    values = summed.to(tl.float32)
    inv_next = rsqrt(tl.sum(values * values, 1) / H + EPS_NEXT)
    tl.store(RSTD_NEXT + rows, inv_next)
    normalized = (values * inv_next[:, None]).to(tl.bfloat16).to(tl.float32)
    tl.store(Y + idx, normalized * tl.load(W_NEXT + c)[None, :].to(tl.float32))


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


@triton.jit
def _sandwich_residual_backward(
    DY,
    SUM,
    A,
    W_NEXT,
    W_POST,
    INV_NEXT,
    INV_POST,
    SKIP,
    DA,
    DB,
    DW_NEXT,
    DW_POST,
    N: tl.constexpr,
    H: tl.constexpr,
    B: tl.constexpr,
    HAS_SKIP: tl.constexpr,
):
    pid = tl.program_id(0)
    cols = tl.arange(0, H)
    w_next = tl.load(W_NEXT + cols).to(tl.float32)
    w_post = tl.load(W_POST + cols).to(tl.float32)
    dw_next = tl.full((H,), 0.0, tl.float32)
    dw_post = tl.full((H,), 0.0, tl.float32)
    for start in range(pid * B, N, tl.num_programs(0) * B):
        rows = start + tl.arange(0, B)
        ix = rows[:, None] * H + cols[None, :]
        valid = rows < N
        dy = tl.load(DY + ix, valid[:, None], other=0.0)
        s = tl.load(SUM + ix, valid[:, None], other=0.0).to(tl.float32)
        inv_n = tl.load(INV_NEXT + rows, valid, other=0.0)
        m_n = dy.to(tl.float32) * w_next[None, :]
        dx_n = inv_n[:, None] * m_n
        dx_n += inv_n[:, None] * (-(1.0 / H) * (inv_n * inv_n * tl.sum(m_n * s, 1))[:, None] * s)
        dw_next += tl.sum((dy * (s * inv_n[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
        if HAS_SKIP:
            skip = tl.load(SKIP + ix, valid[:, None], other=0.0).to(tl.float32)
            d_sum = (dx_n.to(tl.bfloat16).to(tl.float32) + skip).to(tl.bfloat16)
        else:
            d_sum = dx_n.to(tl.bfloat16)
        tl.store(DB + ix, d_sum, valid[:, None])
        a = tl.load(A + ix, valid[:, None], other=0.0).to(tl.float32)
        inv_p = tl.load(INV_POST + rows, valid, other=0.0)
        m_p = d_sum.to(tl.float32) * w_post[None, :]
        da = inv_p[:, None] * m_p
        da += inv_p[:, None] * (-(1.0 / H) * (inv_p * inv_p * tl.sum(m_p * a, 1))[:, None] * a)
        tl.store(DA + ix, da.to(tl.bfloat16), valid[:, None])
        dw_post += tl.sum((d_sum * (a * inv_p[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
    tl.store(DW_NEXT + pid * H + cols, dw_next)
    tl.store(DW_POST + pid * H + cols, dw_post)


def _run_residual_backward(x, weight, inv, skip, dy):
    programs = torch.cuda.get_device_properties(x.device).multi_processor_count
    partial_dw = weight.new_empty((programs, 2048), dtype=torch.float32)
    dx = torch.empty_like(x)
    _, warps = calculate_settings(2048)
    _residual_backward[(programs,)](
        dy.contiguous(), x, weight, inv, skip.contiguous(), dx, partial_dw, inv.numel(), 2048, 4, num_warps=warps
    )
    return dx, partial_dw.sum(0).to(weight.dtype)


def _run_sandwich_backward(a, summed, w_post, w_next, inv_post, inv_next, skip, dy):
    programs = torch.cuda.get_device_properties(a.device).multi_processor_count
    partial_dw = w_next.new_empty((2, programs, 2048), dtype=torch.float32)
    da = torch.empty_like(a)
    db = torch.empty_like(summed)
    _, warps = calculate_settings(2048)
    dy_c = dy.contiguous()
    has_skip = skip is not None
    _sandwich_residual_backward[(programs,)](
        dy_c,
        summed,
        a,
        w_next,
        w_post,
        inv_next,
        inv_post,
        skip.contiguous() if has_skip else dy_c,
        da,
        db,
        partial_dw[0],
        partial_dw[1],
        inv_next.numel(),
        2048,
        4,
        has_skip,
        num_warps=warps,
    )
    reduced = partial_dw.sum(1).to(w_next.dtype)
    return da, db, reduced[1], reduced[0]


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
        dx, dw = _run_residual_backward(x, weight, inv, skip, dy)
        return dx, dw, None


class _AddResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, weight, eps):
        rows = a.numel() // a.size(-1)
        summed = torch.empty_like(a)
        norm = torch.empty_like(a)
        inv = a.new_empty(rows, dtype=torch.float32)
        _add_rows[(rows // 8,)](a, b, weight, summed, norm, inv, 2048, eps, 8, num_warps=8, enable_fp_fusion=False)
        ctx.save_for_backward(summed, weight, inv)
        return summed, norm

    @staticmethod
    @once_differentiable
    def backward(ctx, skip, dy):
        summed, weight, inv = ctx.saved_tensors
        dx, dw = _run_residual_backward(summed, weight, inv, skip, dy)
        return dx, dx, dw, None


class _AddFinalNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, weight, eps):
        rows = a.numel() // a.size(-1)
        summed = torch.empty_like(a)
        norm = torch.empty_like(a)
        inv = a.new_empty(rows, dtype=torch.float32)
        _add_rows[(rows // 8,)](a, b, weight, summed, norm, inv, 2048, eps, 8, num_warps=8, enable_fp_fusion=False)
        ctx.save_for_backward(summed, weight, inv)
        return norm

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        summed, weight, inv = ctx.saved_tensors
        dx, dw = _packed_norm_grad(dy.contiguous().reshape(-1, 2048), summed.reshape(-1, 2048), weight, inv)
        dx = dx.reshape_as(summed)
        return dx, dx, dw, None


class _SandwichResidualNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, w_post, eps_post, w_next, eps_next):
        rows = a.numel() // a.size(-1)
        summed = torch.empty_like(a)
        norm = torch.empty_like(a)
        inv_post = a.new_empty(rows, dtype=torch.float32)
        inv_next = a.new_empty(rows, dtype=torch.float32)
        _sandwich_add_rows[(rows // 4,)](
            a, b, w_post, w_next, summed, norm, inv_post, inv_next, 2048, eps_post, eps_next, 4,
            num_warps=8, enable_fp_fusion=False,
        )
        ctx.save_for_backward(a, summed, w_post, w_next, inv_post, inv_next)
        return summed, norm

    @staticmethod
    @once_differentiable
    def backward(ctx, skip, dy):
        a, summed, w_post, w_next, inv_post, inv_next = ctx.saved_tensors
        da, db, dw_post, dw_next = _run_sandwich_backward(a, summed, w_post, w_next, inv_post, inv_next, skip, dy)
        return da, db, dw_post, None, dw_next, None


class _SandwichFinalNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, a, b, w_post, eps_post, w_next, eps_next):
        rows = a.numel() // a.size(-1)
        summed = torch.empty_like(a)
        norm = torch.empty_like(a)
        inv_post = a.new_empty(rows, dtype=torch.float32)
        inv_next = a.new_empty(rows, dtype=torch.float32)
        _sandwich_add_rows[(rows // 4,)](
            a, b, w_post, w_next, summed, norm, inv_post, inv_next, 2048, eps_post, eps_next, 4,
            num_warps=8, enable_fp_fusion=False,
        )
        ctx.save_for_backward(a, summed, w_post, w_next, inv_post, inv_next)
        return norm

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        a, summed, w_post, w_next, inv_post, inv_next = ctx.saved_tensors
        da, db, dw_post, dw_next = _run_sandwich_backward(a, summed, w_post, w_next, inv_post, inv_next, None, dy)
        return da, db, dw_post, None, dw_next, None


def _pair(x, norm):
    if not x.is_contiguous() or x.dtype != torch.bfloat16:
        raise ValueError("Packed LFM3 residual normalization requires contiguous BF16 hidden states")
    return _ResidualNorm.apply(x, norm.weight, norm.variance_epsilon)


def _add_pair(a, b, norm):
    if not a.is_contiguous() or not b.is_contiguous() or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("Packed LFM3 fused residual normalization requires contiguous BF16 hidden states")
    return _AddResidualNorm.apply(a, b, norm.weight, norm.variance_epsilon)


def _sandwich_pair(a, b, post_norm, next_norm):
    if not a.is_contiguous() or not b.is_contiguous() or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("Packed LFM3 fused sandwich normalization requires contiguous BF16 hidden states")
    return _SandwichResidualNorm.apply(
        a, b, post_norm.weight, post_norm.variance_epsilon, next_norm.weight, next_norm.variance_epsilon
    )


def add_final_norm(a, b, norm):
    """Fuse the final decoder residual addition into ``embedding_norm``."""
    if not a.is_contiguous() or not b.is_contiguous() or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("Packed LFM3 fused final normalization requires contiguous BF16 hidden states")
    return _AddFinalNorm.apply(a, b, norm.weight, norm.variance_epsilon)


def sandwich_final_norm(a, b, post_norm, final_norm):
    """Fuse the final decoder post-FFN norm and residual addition into ``embedding_norm``."""
    if not a.is_contiguous() or not b.is_contiguous() or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16:
        raise ValueError("Packed LFM3 fused final sandwich normalization requires contiguous BF16 hidden states")
    return _SandwichFinalNorm.apply(
        a, b, post_norm.weight, post_norm.variance_epsilon, final_norm.weight, final_norm.variance_epsilon
    )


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
    defer_residual=False,
    **kwargs,
):
    if not layer.training or not torch.is_grad_enabled() or past_key_values is not None:
        if isinstance(hidden_states, tuple):
            if len(hidden_states) == 3:
                hidden_states = hidden_states[0] + hidden_states[2](hidden_states[1])
            else:
                hidden_states = hidden_states[0] + hidden_states[1]
        return original(
            hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            seq_idx=seq_idx,
            **kwargs,
        )
    if isinstance(hidden_states, tuple):
        if len(hidden_states) == 3:
            prev_res, prev_out, prev_post_norm = hidden_states
            if prev_res.shape != (1, tokens, 2048) or prev_out.shape != (1, tokens, 2048):
                raise ValueError("Packed LFM3 residual normalization requires its warmed training shape")
            residual, normalized = _sandwich_pair(prev_out, prev_res, prev_post_norm, layer.operator_norm)
        else:
            prev_res, prev_out = hidden_states
            if prev_res.shape != (1, tokens, 2048) or prev_out.shape != (1, tokens, 2048):
                raise ValueError("Packed LFM3 residual normalization requires its warmed training shape")
            residual, normalized = _add_pair(prev_out, prev_res, layer.operator_norm)
    else:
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
        residual, normalized = _sandwich_pair(output, residual, layer.post_operator_norm, layer.ffn_norm)
    else:
        residual, normalized = _add_pair(output, residual, layer.ffn_norm)
    output = layer.feed_forward(normalized)
    if defer_residual:
        if layer.use_sandwich_norm:
            return (residual, output, layer.post_ffn_norm)
        return (residual, output)
    if layer.use_sandwich_norm:
        output = layer.post_ffn_norm(output)
    return residual + output


def install_residual_norm(model, tokens):
    """Join each residual to the normalized output at the two decoder branch points."""
    if tokens <= 0 or tokens % 8 or not model.model.layers:
        raise ValueError("Packed LFM3 residual normalization requires decoder layers and a pack divisible by eight")
    warmed = set()
    for module in model.model.layers:
        norms = [module.operator_norm, module.ffn_norm]
        if module.use_sandwich_norm:
            norms.extend([module.post_operator_norm, module.post_ffn_norm])
        for norm in norms:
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
                    b = weight.new_zeros((1, tokens, 2048), requires_grad=True)
                    skip2, y2 = _add_pair(x, b, norm)
                    torch.autograd.grad((skip2, y2), (x, b, weight), (torch.ones_like(x), torch.ones_like(y2)))
                    y3 = add_final_norm(x, b, norm)
                    torch.autograd.grad(y3, (x, b, weight), torch.ones_like(y3))
                    skip4, y4 = _sandwich_pair(x, b, norm, norm)
                    torch.autograd.grad((skip4, y4), (x, b, weight), (torch.ones_like(x), torch.ones_like(y4)))
                    y5 = sandwich_final_norm(x, b, norm, norm)
                    torch.autograd.grad(y5, (x, b, weight), torch.ones_like(y5))
                warmed.add(weight.device)
        module.forward = partial(_decoder, module, module.forward, tokens)
    model.model._halo_lfm3_residual_norm = True
