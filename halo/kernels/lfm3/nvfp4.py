"""Block-scaled NVFP4 operands for the SM120 LFM3 training projections."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn import functional as F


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
    if BF16_INPUT:
        # BF16 inputs and E4M3 divisors leave each E2M1 midpoint distinct after FP16 rounding.
        normalized = estimate.to(tl.float16).to(tl.float32)
    else:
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
def _mixed(X, ROW, SCALE, Q, S, T: tl.constexpr, H: tl.constexpr, MULT: tl.constexpr):
    t = tl.program_id(1) * 32 + tl.arange(0, 32)
    h = tl.program_id(0) * 64 + tl.arange(0, 64)
    offset = t[:, None] * H + h[None, :]
    x = tl.load(X + offset).to(tl.float32)
    tl.store(ROW + offset, (x / tl.load(SCALE)).to(tl.float8e4nv))
    pack_tile(tl.trans(x) * MULT, Q, S, h, t, T, 64, 32, True)


def pack_mixed(x, scale, multiplier=1.0):
    """Pack an aligned BF16 matrix for both the FP8 product and the transposed NVFP4 gradient."""
    t, h = x.shape
    if not x.is_contiguous() or t % 128 or h % 128 or x.dtype != torch.bfloat16:
        raise ValueError("Mixed packing requires contiguous, 128-aligned BF16 operands")
    row = torch.empty_like(x, dtype=torch.float8_e4m3fn)
    columns, scales = buffers(x, h, t)
    _mixed[(h // 64, t // 32)](x, row, scale, columns, scales, t, h, multiplier)
    return (row, scale), (columns, scales)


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


@triton.jit
def _pack_both(X, RQ, RS, CQ, CS, T: tl.constexpr, H: tl.constexpr, MULT: tl.constexpr):
    t = tl.program_id(1) * 32 + tl.arange(0, 32)
    h = tl.program_id(0) * 64 + tl.arange(0, 64)
    x = tl.load(X + t[:, None] * H + h[None, :]).to(tl.float32) * MULT
    pack_tile(x, RQ, RS, t, h, H, 32, 64, True)
    pack_tile(tl.trans(x), CQ, CS, h, t, T, 64, 32, True)


def pack_both(x, multiplier=1.0):
    """Pack an aligned BF16 matrix into both row-major and transposed NVFP4 operands in one pass."""
    t, h = x.shape
    if not x.is_contiguous() or t % 128 or h % 128 or x.dtype != torch.bfloat16:
        raise ValueError("Dual NVFP4 packing requires contiguous, 128-aligned BF16 operands")
    rq, rs = buffers(x, t, h)
    cq, cs = buffers(x, h, t)
    _pack_both[(h // 64, t // 32)](x, rq, rs, cq, cs, t, h, multiplier)
    return (rq, rs), (cq, cs)


_device_scales: dict[torch.device, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def backward_scales(device: torch.device) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached (one, inv_65536, inv_64) float32 tensors on ``device`` without per-call H2D copies."""
    cached = _device_scales.get(device)
    if cached is None:
        base = torch.tensor([1.0, 1.0 / 65536.0, 1.0 / 64.0], dtype=torch.float32, device=device)
        cached = (base[0:1], base[1:2], base[2:3])
        _device_scales[device] = cached
    return cached


class _NVFP4BackwardLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight):
        flat = x.reshape(-1, x.size(-1)).contiguous()
        columns, scale = pack_transposed(flat)
        out = F.linear(x, weight)
        ctx.save_for_backward(weight, columns, scale)
        ctx.input_shape = x.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weight, columns, scale = ctx.saved_tensors
        gflat = grad.reshape(-1, grad.size(-1)).contiguous()
        dy_nv, dyt = pack_both(gflat, 65536.0)
        one, inv_65536, inv_64 = backward_scales(gflat.device)
        dx = scaled_product(dy_nv, pack_transposed(weight, 64.0), inv_65536, inv_64)
        dw = scaled_product(dyt, (columns, scale), inv_65536, one)
        return dx.reshape(ctx.input_shape), dw


def nvfp4_linear(x, weight):
    """Exact BF16 forward linear projection with SM120 NVFP4 dX and dW backward."""
    return _NVFP4BackwardLinear.apply(x, weight)


def matmul(a, b):
    x, sx = a
    w, sw = b
    return torch._scaled_mm(
        x.view(torch.float4_e2m1fn_x2), w.view(torch.float4_e2m1fn_x2).T, sx, sw, out_dtype=torch.bfloat16
    )


def scaled_product(a, b, global_a, global_b):
    """Apply the tensor-wide backward scales alongside the existing per-block NVFP4 scales."""
    x, sx = a
    w, sw = b
    recipe = [F.ScalingType.BlockWise1x16, F.ScalingType.TensorWise]
    swizzle = [F.SwizzleType.SWIZZLE_32_4_4, F.SwizzleType.NO_SWIZZLE]
    return F.scaled_mm(
        x.view(torch.float4_e2m1fn_x2),
        w.view(torch.float4_e2m1fn_x2).T,
        [sx, global_a],
        recipe,
        [sw, global_b],
        recipe,
        swizzle,
        swizzle,
        output_dtype=torch.bfloat16,
    )
