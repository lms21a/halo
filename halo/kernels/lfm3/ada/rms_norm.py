"""Release-rounded LFM3 RMSNorm with optional E4M3 saved activations."""

from functools import partial

import torch
import triton
import triton.language as tl
from liger_kernel.ops.rms_norm import _block_rms_norm_backward_kernel, rms_norm_backward
from liger_kernel.ops.utils import calculate_settings
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import rsqrt


@triton.jit
def _forward(X, W, Y, RSTD, H: tl.constexpr, EPS: tl.constexpr, Q=None):
    row = tl.program_id(0)
    lane = tl.arange(0, 32)
    # PyTorch 2.11 accumulates four FP32 values per lane before reducing the 32 lane sums.
    a0 = tl.full((32,), 0.0, tl.float32)
    a1 = tl.full((32,), 0.0, tl.float32)
    a2 = tl.full((32,), 0.0, tl.float32)
    a3 = tl.full((32,), 0.0, tl.float32)
    # Match PyTorch CUDA Reduce.cuh's input-vectorized mean: one warp
    # per row, four serial accumulators, then a descending warp reduction.
    for block in tl.static_range(H // 128):
        base = row * H + block * 128 + lane * 4
        x0 = tl.load(X + base).to(tl.float32)
        x1 = tl.load(X + base + 1).to(tl.float32)
        x2 = tl.load(X + base + 2).to(tl.float32)
        x3 = tl.load(X + base + 3).to(tl.float32)
        a0 = a0 + x0 * x0
        a1 = a1 + x1 * x1
        a2 = a2 + x2 * x2
        a3 = a3 + x3 * x3
    total = tl.sum(((a0 + a1) + a2) + a3, 0)
    scale = rsqrt(total / H + EPS)
    tl.store(RSTD + row, scale)
    col = tl.arange(0, H)
    x = tl.load(X + row * H + col).to(tl.float32)
    if Q is not None:
        tl.store(Q + row * H + col, (x * scale * 8.0).to(tl.float8e4nv))
    normalized = (x * scale).to(X.dtype.element_ty).to(tl.float32)
    weight = tl.load(W + col).to(tl.float32)
    tl.store(Y + row * H + col, normalized * weight)


@triton.jit
def _rows_128(
    X,
    W,
    Y,
    RSTD,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    COMPACT=None,
    HEADS: tl.constexpr = 1,
    TOKEN_STRIDE: tl.constexpr = 0,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    starts = rows * 128
    if COMPACT is not None:
        starts = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * 128
    lane = tl.arange(0, 32)
    ix = starts[:, None] + lane[None, :] * 4
    x0 = tl.load(X + ix).to(tl.float32)
    x1 = tl.load(X + ix + 1).to(tl.float32)
    x2 = tl.load(X + ix + 2).to(tl.float32)
    x3 = tl.load(X + ix + 3).to(tl.float32)
    total = tl.sum(((x0 * x0 + x1 * x1) + x2 * x2) + x3 * x3, 1)
    scale = rsqrt(total / 128.0 + EPS)
    tl.store(RSTD + rows, scale)
    out_ix = rows[:, None] * 128 + lane[None, :] * 4
    if COMPACT is not None:
        tl.store(COMPACT + out_ix, x0.to(tl.bfloat16))
        tl.store(COMPACT + out_ix + 1, x1.to(tl.bfloat16))
        tl.store(COMPACT + out_ix + 2, x2.to(tl.bfloat16))
        tl.store(COMPACT + out_ix + 3, x3.to(tl.bfloat16))
    w0 = tl.load(W + lane * 4)[None, :].to(tl.float32)
    w1 = tl.load(W + lane * 4 + 1)[None, :].to(tl.float32)
    w2 = tl.load(W + lane * 4 + 2)[None, :].to(tl.float32)
    w3 = tl.load(W + lane * 4 + 3)[None, :].to(tl.float32)
    s = scale[:, None]
    tl.store(Y + out_ix, (x0 * s).to(tl.bfloat16).to(tl.float32) * w0)
    tl.store(Y + out_ix + 1, (x1 * s).to(tl.bfloat16).to(tl.float32) * w1)
    tl.store(Y + out_ix + 2, (x2 * s).to(tl.bfloat16).to(tl.float32) * w2)
    tl.store(Y + out_ix + 3, (x3 * s).to(tl.bfloat16).to(tl.float32) * w3)


@triton.jit
def _rows(
    X,
    W,
    Y,
    RSTD,
    H: tl.constexpr,
    EPS: tl.constexpr,
    ROWS: tl.constexpr,
    COMPACT=None,
    HEADS: tl.constexpr = 1,
    TOKEN_STRIDE: tl.constexpr = 0,
):
    rows = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    starts = rows * H
    if COMPACT is not None:
        starts = (rows // HEADS) * TOKEN_STRIDE + (rows % HEADS) * H
    lane = tl.arange(0, 32)
    a0 = tl.full((ROWS, 32), 0.0, tl.float32)
    a1 = tl.full((ROWS, 32), 0.0, tl.float32)
    a2 = tl.full((ROWS, 32), 0.0, tl.float32)
    a3 = tl.full((ROWS, 32), 0.0, tl.float32)
    for block in tl.static_range(H // 128):
        ix = starts[:, None] + block * 128 + lane[None, :] * 4
        x0 = tl.load(X + ix).to(tl.float32)
        x1 = tl.load(X + ix + 1).to(tl.float32)
        x2 = tl.load(X + ix + 2).to(tl.float32)
        x3 = tl.load(X + ix + 3).to(tl.float32)
        a0 = a0 + x0 * x0
        a1 = a1 + x1 * x1
        a2 = a2 + x2 * x2
        a3 = a3 + x3 * x3
    total = tl.sum(((a0 + a1) + a2) + a3, 1)
    scale = rsqrt(total / H + EPS)
    tl.store(RSTD + rows, scale)
    c = tl.arange(0, H)
    idx = rows[:, None] * H + c[None, :]
    x = tl.load(X + starts[:, None] + c[None, :]).to(tl.float32)
    if COMPACT is not None:
        tl.store(COMPACT + idx, x)
    normalized = (x * scale[:, None]).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + idx, normalized * tl.load(W + c)[None, :].to(tl.float32))


@triton.jit
def _square(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, index < N, other=0.0).to(tl.float32)
    tl.store(Y + index, x * x, index < N)


@triton.jit
def _apply(X, W, RSTD, Y, N: tl.constexpr, H: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + index, index < N, other=0.0).to(tl.float32)
    scale = tl.load(RSTD + index // H, index < N, other=0.0)
    normalized = (x * scale).to(X.dtype.element_ty).to(tl.float32)
    weight = tl.load(W + index % H).to(tl.float32)
    tl.store(Y + index, normalized * weight, index < N)


def _packed_norm_grad(grad, source, weight, rstd):
    """Liger writes every dX element once. Keep dX separate because residuals can share the incoming gradient."""
    rows, width = source.shape
    block, warps = calculate_settings(width)
    programs = torch.cuda.get_device_properties(source.device).multi_processor_count
    dx = torch.empty_like(grad)
    dw = weight.new_empty((programs, width), dtype=torch.float32)
    _block_rms_norm_backward_kernel[(programs,)](
        grad,
        grad.stride(0),
        dx,
        dx.stride(0),
        source,
        source.stride(0),
        tl.bfloat16,
        weight,
        weight.stride(0),
        rstd,
        rstd.stride(0),
        dw,
        dw.stride(0),
        rows,
        width,
        0.0,
        0,
        elementwise_affine=True,
        BLOCK_SIZE=block,
        BLOCK_ROW=4 if width == 2048 else 16,
        num_warps=warps,
    )
    return dx, dw.sum(dim=0).to(weight.dtype)


class _LFM3RMSNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, eps, fused_rows):
        ctx.packed_backward = False
        rows = x.numel() // x.shape[-1]
        if (
            fused_rows
            and x.dtype == torch.bfloat16
            and x.shape[-1] in (128, 2048)
            and rows % 8 == 0
            and torch.__version__.startswith("2.11.")
        ):
            ctx.packed_backward = True
            # The joined projection interleaves all heads for each token. Save the compact
            # BF16 source for Liger while normalizing, so it needs a single input traversal.
            joined = (
                not x.is_contiguous()
                and x.ndim == 4
                and x.size(0) == 1
                and x.size(-1) == 128
                and x.stride()[-2:] == (128, 1)
            )
            source = x.new_empty(x.shape) if joined else x.contiguous()
            output = torch.empty_like(source)
            rstd = torch.empty(rows, device=x.device, dtype=torch.float32)
            if x.shape[-1] == 128 and rows % 32 == 0:
                _rows_128[(rows // 32,)](
                    x if joined else source,
                    weight,
                    output,
                    rstd,
                    eps,
                    32,
                    source if joined else None,
                    x.size(2) if joined else 1,
                    x.stride(1) if joined else 0,
                    num_warps=4,
                    enable_fp_fusion=False,
                )
            else:
                _rows[(rows // 8,)](
                    x if joined else source,
                    weight,
                    output,
                    rstd,
                    x.shape[-1],
                    eps,
                    8,
                    source if joined else None,
                    x.size(2) if joined else 1,
                    x.stride(1) if joined else 0,
                    num_warps=8,
                    enable_fp_fusion=False,
                )
            ctx.save_for_backward(source, weight, rstd)
            return output
        source = x.contiguous()
        if (
            source.dtype == torch.bfloat16
            and source.shape[-1] in (128, 2048)
            and rows >= 16
            and torch.__version__.startswith("2.10.")
        ):
            output = torch.empty_like(source)
            rstd = torch.empty(rows, device=source.device, dtype=torch.float32)
            _forward[(rows,)](source, weight, output, rstd, source.shape[-1], eps, num_warps=4, enable_fp_fusion=False)
            ctx.save_for_backward(source, weight, rstd)
            return output
        # Keep the exact reference mean reduction and rsqrt. Fuse only the
        # casts/pointwise operations surrounding them, including the BF16
        # rounding before multiplication by the learned weight.
        squared = torch.empty_like(source, dtype=torch.float32)
        _square[(triton.cdiv(source.numel(), 1024),)](source, squared, source.numel(), 1024)
        rstd = torch.rsqrt(squared.mean(-1, keepdim=True) + eps)
        output = torch.empty_like(source)
        _apply[(triton.cdiv(source.numel(), 1024),)](
            source, weight, rstd, output, source.numel(), source.shape[-1], 1024
        )
        ctx.save_for_backward(source, weight, rstd.reshape(-1))
        return output

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_output):
        source, weight, rstd = ctx.saved_tensors
        width = source.shape[-1]
        grad = grad_output.contiguous().reshape(-1, width)
        flat = source.reshape(-1, width)
        if ctx.packed_backward:
            dx, dw = _packed_norm_grad(grad, flat, weight, rstd)
        else:
            block, warps = calculate_settings(width)
            dx, dw = rms_norm_backward(grad, flat, weight, rstd, 0.0, 0, block, warps, False, None)
        return dx.reshape_as(source), dw, None, None


def lfm3_rms_norm(x, weight, eps, *, fused_rows=False):
    return _LFM3RMSNorm.apply(x, weight, eps, fused_rows)


def _packed_norm(module, original, rows, fused_rows, x):
    if not module.training or not torch.is_grad_enabled():
        return original(x)
    if x.dtype != torch.bfloat16 or x.numel() != rows * module.weight.numel() or x.shape[-1] != module.weight.numel():
        raise ValueError("Fused LFM3 RMSNorm requires its warmed BF16 pack shape")
    return lfm3_rms_norm(x, module.weight, module.variance_epsilon, fused_rows=fused_rows)


def install_packed_rms_norm(model, tokens, *, fused_rows=False):
    """Warm one forward and backward for each hidden, query and key normalization shape."""
    if model.config.model_type != "lfm3" or torch.cuda.get_device_capability() != (12, 0) or tokens < 1:
        raise ValueError("Fused packed RMSNorm requires LFM3 on SM120 and a positive token count")
    heads = {"q_norm": model.config.num_attention_heads, "k_norm": model.config.num_key_value_heads}
    warmed = set()
    for name, module in model.named_modules():
        if type(module).__name__ != "Lfm3RMSNorm":
            continue
        weight = module.weight
        if (
            not weight.is_cuda
            or weight.dtype != torch.bfloat16
            or weight.ndim != 1
            or weight.numel() not in (128, 2048)
        ):
            raise ValueError("Fused LFM3 RMSNorm requires a BF16 CUDA weight of width 128 or 2048")
        rows = tokens * heads.get(name.rsplit(".", 1)[-1], 1)
        shape = (rows, weight.numel())
        forward = partial(_packed_norm, module, module.forward, rows, fused_rows)
        if shape not in warmed:
            with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(weight.device):
                x = weight.new_ones(shape, requires_grad=True)
                y = lfm3_rms_norm(x, weight, module.variance_epsilon, fused_rows=fused_rows)
                torch.autograd.grad(y, (x, weight), torch.ones_like(y))
            warmed.add(shape)
        module.forward = forward
    if not warmed:
        raise ValueError("The LFM3 decoder has no supported RMSNorm modules")


@triton.jit
def _restore(Q, R, X, N, H: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    y = tl.load(Q + i, i < N, other=0.0).to(tl.float32) * 0.125
    rs = tl.load(R + i // H, i < N, other=1.0)
    tl.store(X + i, y / rs, i < N)


class SavedNorm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        src = x.contiguous()
        h = src.size(-1)
        rows = src.numel() // h
        assert h in (128, 2048) and src.dtype == torch.bfloat16
        out = torch.empty_like(src)
        q = src.new_empty(src.shape, dtype=torch.float8_e4m3fn)
        inv = src.new_empty(rows, dtype=torch.float32)
        _forward[(rows,)](src, w, out, inv, h, eps, q, num_warps=4, enable_fp_fusion=False)
        ctx.save_for_backward(q, w, inv)
        return out

    @staticmethod
    def backward(ctx, grad):
        q, w, inv = ctx.saved_tensors
        h = q.size(-1)
        x = q.new_empty(q.shape, dtype=torch.bfloat16)
        _restore[(triton.cdiv(q.numel(), 1024),)](q, inv, x, q.numel(), h, 1024)
        block, warps = calculate_settings(h)
        dx, dw = rms_norm_backward(
            grad.contiguous().reshape(-1, h), x.reshape(-1, h), w, inv, 0.0, 0, block, warps, False, None
        )
        return dx.reshape_as(x), dw, None
