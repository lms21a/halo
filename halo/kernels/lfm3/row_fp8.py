"""Per-axis E4M3 operands for the three LFM3 MLP projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def _quantize_rows(X, Q, S, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    x = tl.load(X + row * K + col, col < K, other=0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 0) / 448.0, 1.0e-12)
    tl.store(Q + row * K + col, tl.minimum(tl.maximum(x / scale, -448.0), 448.0), col < K)
    tl.store(S + row, scale)


def quantize_rows(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    if x.ndim != 2 or not x.is_cuda or not x.is_contiguous() or x.dtype not in (torch.bfloat16, torch.float16):
        raise ValueError("FP8 quantization requires a contiguous 2D CUDA BF16/FP16 tensor")
    if min(x.shape) <= 0 or x.size(1) > 32768:
        raise ValueError("FP8 row width must be in [1, 32768]")
    q = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    scales = torch.empty(x.size(0), device=x.device, dtype=torch.float32)
    _quantize_rows[(x.size(0),)](x, q, scales, x.size(1), triton.next_power_of_2(x.size(1)))
    return q, scales


@triton.jit
def _column_amax(
    X, PARTIAL, T, C: tl.constexpr, ST: tl.constexpr, SC: tl.constexpr, BT: tl.constexpr, BC: tl.constexpr
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    x = tl.load(X + t[:, None] * ST + c[None, :] * SC, (t[:, None] < T) & (c[None, :] < C), other=0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=0)
    invalid = tl.sum(((x != x) | (tl.abs(x) == float("inf"))).to(tl.int32), axis=0) > 0
    amax = tl.where(invalid, float("nan"), amax)
    tl.store(PARTIAL + tl.program_id(0) * C + c, amax, c < C)


@triton.jit
def _column_scales(PARTIAL, S, C: tl.constexpr, PARTS, BP: tl.constexpr, BC: tl.constexpr):
    part = tl.arange(0, BP)
    c = tl.program_id(0) * BC + tl.arange(0, BC)
    amax = tl.load(PARTIAL + part[:, None] * C + c[None, :], (part[:, None] < PARTS) & (c[None, :] < C), other=0)
    # A zero channel has scale 1. Tiny nonzero gradients keep their own
    # scale rather than being clamped to an activation-sized epsilon.
    maximum = tl.max(amax, axis=0)
    invalid = tl.sum((amax != amax).to(tl.int32), axis=0) > 0
    scale = tl.where(maximum == 0, 1.0, tl.maximum(maximum / 448.0, 1.0e-38))
    scale = tl.where(invalid, float("nan"), scale)
    tl.store(S + c, scale, c < C)


@triton.jit
def _quantize_transpose(
    X, S, Q, T, C: tl.constexpr, ST: tl.constexpr, SC: tl.constexpr, PAD_T, BT: tl.constexpr, BC: tl.constexpr
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    x = tl.load(X + t[:, None] * ST + c[None, :] * SC, (t[:, None] < T) & (c[None, :] < C), other=0).to(tl.float32)
    scale = tl.load(S + c, c < C, other=1.0)
    quantized = tl.minimum(tl.maximum(x / scale[None, :], -448.0), 448.0)
    stride = tl.multiple_of(PAD_T, 128)
    tl.store(Q + c[None, :] * stride + t[:, None], quantized, (t[:, None] < PAD_T) & (c[None, :] < C))


def quantize_columns(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    tokens, channels = x.shape
    # Align GEMM reduction strides without adding any model/loss positions.
    # Native FP8 tensor-core loads otherwise become slow for uneven packs.
    padded_tokens = triton.cdiv(tokens, 128) * 128
    partial = torch.empty((triton.cdiv(tokens, 256), channels), device=x.device, dtype=torch.float32)
    scales = torch.empty(channels, device=x.device, dtype=torch.float32)
    quantized = torch.empty((channels, padded_tokens), device=x.device, dtype=torch.float8_e4m3fn)
    _column_amax[(partial.shape[0], triton.cdiv(channels, 64))](
        x, partial, tokens, channels, *x.stride(), 256, 64, num_warps=8
    )
    _column_scales[(triton.cdiv(channels, 64),)](
        partial, scales, channels, partial.shape[0], triton.next_power_of_2(partial.shape[0]), 64
    )
    _quantize_transpose[(triton.cdiv(padded_tokens, 64), triton.cdiv(channels, 64))](
        x, scales, quantized, tokens, channels, *x.stride(), padded_tokens, 64, 64, num_warps=4
    )
    return quantized, scales


@triton.jit
def _rescale(PRODUCT, LEFT, RIGHT, OUT, M, N: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    product = tl.load(PRODUCT + i, i < M * N, other=0.0)
    left = tl.load(LEFT + i // N, i < M * N, other=1.0)
    right = tl.load(RIGHT + i % N)
    tl.store(OUT + i, product * (left * right), i < M * N)


def fp8_product(left, right):
    """Compute left @ right.T from E4M3 rows, with FP32 accumulation and rescaling."""
    a, row_scale = left
    b, column_scale = right
    unit = row_scale.new_ones(1)
    product = torch._scaled_mm(a, b.T, scale_a=unit, scale_b=unit, out_dtype=torch.float32, use_fast_accum=False)
    out = torch.empty_like(product, dtype=torch.bfloat16)
    _rescale[(triton.cdiv(out.numel(), 512),)](product, row_scale, column_scale, out, *out.shape, 512)
    return out


@triton.jit(do_not_specialize=["tokens"])
def _forward_mm(
    A, W, AS, WS, Y, tokens, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    reduction = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + reduction
        a = tl.load(A + rows[:, None] * K + k[None, :], (rows[:, None] < tokens) & (k[None, :] < K), other=0.0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0.0)
        acc = tl.dot(a, w, acc)
    acc *= tl.load(AS + rows, rows < tokens, other=0.0)[:, None]
    acc *= tl.load(WS + cols, cols < N, other=0.0)[None, :]
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < tokens) & (cols[None, :] < N))


def forward_product(left, right):
    a, a_scale = left
    w, w_scale = right
    tokens, width = a.shape
    channels = w.size(0)
    out = a.new_empty((tokens, channels), dtype=torch.bfloat16)
    _forward_mm[(triton.cdiv(tokens, 128), triton.cdiv(channels, 64))](
        a, w, a_scale, w_scale, out, tokens, channels, width, 128, 64, 128, num_warps=4, num_stages=3
    )
    return out
