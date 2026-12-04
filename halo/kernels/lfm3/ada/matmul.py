"""E4M3 projections with bounded FP16 partial sums and FP32 accumulation."""

import torch
import triton
import triton.language as tl

from halo.kernels.lfm3 import tensor_fp8 as fp


@triton.jit
def _mm(
    A,
    B,
    C,
    SA,
    SB,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    p = tl.program_id(0)
    nt = tl.cdiv(N, BN)
    first = p // (8 * nt) * 8
    group = tl.minimum(8, tl.cdiv(M, BM) - first)
    i = (first + p % (8 * nt) % group) * BM + tl.arange(0, BM)
    j = (p % (8 * nt) // group) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    a = A + i[:, None] * K + k[None, :]
    b = B + j[:, None] * K + k[None, :]
    result = tl.full((BM, BN), 0, tl.float32)
    for tile in range(K // BK):
        x = tl.load(a + tile * BK)
        y = tl.load(b + tile * BK)
        result += tl.dot(x, tl.trans(y), out_dtype=tl.float16).to(tl.float32)
    out = result * (tl.load(SA) * tl.load(SB))
    tl.store(C + i[:, None] * N + j[None, :], out)


def pack(x, **kwargs):
    return fp.quantize(x, scale=fp.tensor_scale(x) * 32.0, **kwargs)


def product(a, b, out=None):
    x, s = a
    w, ws = b
    m, k = x.shape
    n = w.size(0)
    assert w.shape[1] == k and x.is_contiguous() and w.is_contiguous()
    if m % 128 or n % 128 or k % 128:
        raise ValueError("Ada FP8 products require M, N and K divisible by 128")
    if torch.cuda.get_device_capability(x.device) == (12, 0):
        if out is None:
            return fp.scaled_mm(a, b)
        return torch.ops.aten._scaled_mm.out(x, w.T, s, ws, out_dtype=torch.bfloat16, use_fast_accum=False, out=out)
    if out is None:
        out = x.new_empty((m, n), dtype=torch.bfloat16)
    _mm[(m // 128 * (n // 128),)](
        x, w, out, s, ws, m, n, k, 128, 128, 128, num_warps=4 if k == 15360 else 8, num_stages=2 if k == 15360 else 3
    )
    return out


@triton.jit
def _proj(
    X, W, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid = tl.program_id(0)
    nc = N // BN
    first = pid // (8 * nc) * 8
    g = tl.minimum(8, M // BM - first)
    i = (first + pid % (8 * nc) % g) * BM + tl.arange(0, BM)
    j = (pid % (8 * nc) // g) * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    out = tl.full((BM, BN), 0, tl.float32)
    for t in range(K // BK):
        x = tl.load(X + i[:, None] * K + t * BK + k[None, :]).to(tl.float16)
        w = tl.load(W + j[:, None] * K + t * BK + k[None, :]).to(tl.float16)
        out += tl.dot(x, tl.trans(w), out_dtype=tl.float16).to(tl.float32)
    tl.store(Y + i[:, None] * N + j[None, :], out)


def half_projection(x, w):
    h = x.size(-1)
    m = x.numel() // h
    n = w.size(0)
    assert x.is_contiguous() and w.is_contiguous() and m % 128 == n % 128 == h % 64 == 0
    y = x.new_empty((*x.shape[:-1], n))
    _proj[(m // 128 * (n // 128),)](x, w, y, m, n, h, 128, 128, 64, num_warps=8, num_stages=2)
    return y
