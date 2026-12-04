"""Block-scaled NVFP4 operands for the SM120 LFM3 training projections."""

import torch
import triton
import triton.language as tl


@triton.jit
def pack_tile(
    values,
    packed,
    scales,
    rows,
    cols,
    K: tl.constexpr,
    R: tl.constexpr,
    C: tl.constexpr,
    BF16_INPUT: tl.constexpr = False,
):
    blocks = tl.reshape(values, (R * C // 16, 16))
    maximum = tl.max(tl.abs(blocks), 1)
    # BF16 maxima times a power of two stay exactly representable in FP32.
    raw_scale = maximum * (1.0 / 6.0) if BF16_INPUT else tl.div_rn(maximum, 6.0)
    scale = tl.clamp(raw_scale, 0.001953125, 448.0).to(tl.float8e4nv)
    divisor = scale.to(tl.float32)[:, None]
    reciprocal = 1.0 / divisor
    estimate = blocks * reciprocal
    remainder = tl.fma(-estimate, divisor, blocks)
    normalized = tl.fma(remainder, reciprocal, estimate)
    normalized = tl.where(blocks == 0.0, blocks, normalized)
    lo, hi = tl.split(tl.reshape(normalized, (R, C // 2, 2)))
    byte = tl.inline_asm_elementwise(
        asm="{ .reg .b8 p; cvt.rn.satfinite.e2m1x2.f32 p, $2, $1; mov.b32 $0, {p,0,0,0}; }",
        constraints="=r,f,f",
        args=[lo, hi],
        dtype=tl.int32,
        is_pure=True,
        pack=1,
    ).to(tl.uint8)
    first = tl.min(cols, 0)
    tl.store(packed + rows[:, None] * (K // 2) + (first // 2 + tl.arange(0, C // 2))[None, :], byte)
    # cuBLAS interleaves four consecutive scales for each of 128 rows in a 512-byte tile.
    groups = first // 16 + tl.arange(0, C // 16)
    offsets = (
        (rows // 128)[:, None] * (K // 64) * 512
        + (groups // 4)[None, :] * 512
        + (rows % 32)[:, None] * 16
        + ((rows % 128) // 32)[:, None] * 4
        + (groups % 4)[None, :]
    )
    tl.store(scales + offsets, tl.reshape(scale, (R, C // 16)))


def buffers(x, rows, cols):
    return x.new_empty((rows, cols // 2), dtype=torch.uint8), x.new_empty(rows * cols // 16, dtype=torch.float8_e4m3fn)


@triton.jit
def _transpose(X, Q, S, K: tl.constexpr, H: tl.constexpr, MULT: tl.constexpr):
    tokens = tl.program_id(0) * 32 + tl.arange(0, 32)
    features = tl.program_id(1) * 64 + tl.arange(0, 64)
    x = tl.load(X + tokens[:, None] * H + features[None, :]).to(tl.float32)
    pack_tile(tl.trans(x) * MULT, Q, S, features, tokens, K, 64, 32)


def pack_transposed(x, multiplier=1.0):
    rows, cols = x.shape
    if not x.is_contiguous() or rows % 128 or cols % 128:
        raise ValueError("NVFP4 transpose requires contiguous matrices with both dimensions divisible by 128")
    packed, scales = buffers(x, cols, rows)
    _transpose[(rows // 32, cols // 64)](x, packed, scales, rows, cols, multiplier)
    return packed, scales


@triton.jit
def _transpose_pair(G, U, Q, S, N: tl.constexpr, H: tl.constexpr):
    rows = tl.program_id(0) * 32 + tl.arange(0, 32)
    cols = tl.program_id(1) * 64 + tl.arange(0, 64)
    offset = rows[:, None] * H + cols[None, :]
    x = tl.load(G + offset) if tl.program_id(2) == 0 else tl.load(U + offset)
    pack_tile(tl.trans(x.to(tl.float32)) * 64.0, Q, S, cols, rows + tl.program_id(2) * N, 2 * N, 64, 32)


def pack_gate_up(gate, up):
    width, hidden = gate.shape
    packed, scales = buffers(gate, hidden, 2 * width)
    _transpose_pair[(width // 32, hidden // 64, 2)](gate, up, packed, scales, width, hidden)
    return packed, scales


def matmul(a, b):
    x, sx = a
    w, sw = b
    return torch._scaled_mm(
        x.view(torch.float4_e2m1fn_x2), w.view(torch.float4_e2m1fn_x2).T, sx, sw, out_dtype=torch.bfloat16
    )
