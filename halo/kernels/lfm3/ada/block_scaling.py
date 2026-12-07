"""Block-scaled E4M3 GEMMs. Each 128-wide inner product is bounded and accumulated into FP32."""

import torch
import triton
import triton.language as tl


@triton.jit
def _pack(X, R, RT, S, M: tl.constexpr, K: tl.constexpr):
    i = tl.program_id(0) * 128 + tl.arange(0, 128)
    j = tl.program_id(1) * 128 + tl.arange(0, 128)
    v = tl.load(X + i[:, None] * K + j[None, :]).to(tl.float32)
    scale = tl.maximum(tl.max(tl.max(tl.abs(v), 1), 0) / 20.0, 1e-20)
    v = (v / scale).to(tl.float8e4nv)
    if R is not None:
        tl.store(R + i[:, None] * K + j[None, :], v)
    if RT is not None:
        tl.store(RT + j[:, None] * M + i[None, :], tl.trans(v))
    tl.store(S + tl.program_id(0) * (K // 128) + tl.program_id(1), scale)


def pack(x, *, row=True, column=False):
    x = x.contiguous()
    m, k = x.shape
    assert m % 128 == k % 128 == 0
    s = x.new_empty((m // 128, k // 128), dtype=torch.float32)
    a = x.new_empty((m, k), dtype=torch.float8_e4m3fn) if row else None
    b = x.new_empty((k, m), dtype=torch.float8_e4m3fn) if column else None
    _pack[s.shape](x, a, b, s, m, k, num_warps=8)
    return (a, s), (b, s.T)


@triton.jit
def _mm(
    A,
    B,
    SA,
    SB,
    C,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    AM: tl.constexpr,
    AK: tl.constexpr,
    BN0: tl.constexpr,
    BK0: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
):
    pid = tl.program_id(0)
    nc = N // BN
    first = pid // (8 * nc) * 8
    g = tl.minimum(8, M // BM - first)
    mi = first + pid % (8 * nc) % g
    nj = pid % (8 * nc) // g
    i = mi * BM + tl.arange(0, BM)
    j = nj * BN + tl.arange(0, BN)
    k = tl.arange(0, 128)
    v = tl.full((BM, BN), 0, tl.float32)
    for t in range(K // 128):
        a = tl.load(A + i[:, None] * K + t * 128 + k[None, :])
        b = tl.load(B + j[:, None] * K + t * 128 + k[None, :])
        s = tl.load(SA + (mi * BM // 128) * AM + t * AK) * tl.load(SB + (nj * BN // 128) * BN0 + t * BK0)
        v += tl.dot(a, tl.trans(b), out_dtype=tl.float16).to(tl.float32) * s
    tl.store(C + i[:, None] * N + j[None, :], v)


def block_product(left, right, out):
    a, sa = left
    b, sb = right
    m, k = a.shape
    n = b.size(0)
    assert (
        a.is_contiguous()
        and b.is_contiguous()
        and sa.shape == (m // 128, k // 128)
        and sb.shape == (n // 128, k // 128)
    )
    _mm[(m // 128 * (n // 128),)](
        a, b, sa, sb, out, m, n, k, *sa.stride(), *sb.stride(), 128, 128, num_warps=8, num_stages=3
    )
    return out
