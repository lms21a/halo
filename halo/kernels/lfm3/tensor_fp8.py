"""Compact learner activations and tensor-scaled E4M3 matrix operands on SM89."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from triton.language.extra.cuda.libdevice import rint


@triton.jit
def _compress(X, Q, S, N, GROUP: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    i = row[:, None] * GROUP + tl.arange(0, GROUP)[None, :]
    x = tl.load(X + i, i < N, other=0.0).to(tl.float32)
    scale = tl.maximum(tl.max(tl.abs(x), 1) / 127.0, 1.0e-30)
    tl.store(Q + i, rint(x / scale[:, None]).to(tl.int8), i < N)
    tl.store(S + row, scale, row * GROUP < N)


@triton.jit
def _expand(Q, S, X, N, GROUP: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    q = tl.load(Q + i, i < N, other=0.0).to(tl.float32)
    scale = tl.load(S + i // GROUP, i < N, other=0.0)
    tl.store(X + i, q * scale, i < N)


def compress_bf16(x):
    n = x.numel()
    q = torch.empty_like(x, dtype=torch.int8)
    scale = x.new_empty(triton.cdiv(n, 128), dtype=torch.float32)
    _compress[(triton.cdiv(n, 16 * 128),)](x, q, scale, n, 128, 16)
    return q, scale


def expand_bf16(q, scale):
    x = torch.empty_like(q, dtype=torch.bfloat16)
    _expand[(triton.cdiv(q.numel(), 1024),)](q, scale, x, q.numel(), 128, 1024)
    return x


@triton.jit
def _absolute_maximum(X, PARTIAL, N, BLOCK: tl.constexpr, SECOND=None):
    if SECOND is not None:  # noqa: SIM102 - specialize away the optional pointer before runtime branching.
        if tl.program_id(1) == 1:
            X = SECOND
            PARTIAL += tl.num_programs(0)
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    x = tl.load(X + i, i < N, other=0.0).to(tl.float32)
    maximum = tl.max(tl.abs(x), 0)
    invalid = tl.sum(((x != x) | (tl.abs(x) == float("inf"))).to(tl.int32), 0)
    tl.store(PARTIAL + tl.program_id(0), tl.where(invalid != 0, float("nan"), maximum))


@triton.jit
def _scale_from_maxima(PARTIAL, SCALE, N, BLOCK: tl.constexpr):
    i = tl.arange(0, BLOCK)
    x = tl.load(PARTIAL + i, i < N, other=0.0)
    maximum = tl.max(x, 0)
    scale = tl.where(maximum == 0.0, 1.0, tl.maximum(maximum / 448.0, 1.0e-38))
    tl.store(SCALE, tl.where(tl.sum((x != x).to(tl.int32), 0) != 0, float("nan"), scale))


def scale_from_maxima(partial):
    if partial.numel() > 65536:
        partial = partial.amax().reshape(1)
    scale = partial.new_empty(1)
    _scale_from_maxima[(1,)](partial, scale, partial.numel(), triton.next_power_of_2(partial.numel()), num_warps=8)
    return scale


def tensor_scale(x):
    partial = x.new_empty(triton.cdiv(x.numel(), 4096), dtype=torch.float32)
    _absolute_maximum[(partial.numel(),)](x, partial, x.numel(), 4096, num_warps=8)
    return scale_from_maxima(partial)


@triton.jit
def _convert(
    X,
    ROW,
    COLUMN,
    SCALE,
    T,
    WIDTH: tl.constexpr,
    PADDED_T,
    STORE_ROW: tl.constexpr,
    STORE_COLUMN: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    SECOND=None,
):
    if SECOND is not None:  # noqa: SIM102 - specialize away the optional pointer before runtime branching.
        if tl.program_id(2) == 1:
            X = SECOND
            COLUMN += T
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * BC + tl.arange(0, BC)
    valid = (t[:, None] < T) & (c[None, :] < WIDTH)
    x = tl.load(X + t[:, None] * WIDTH + c[None, :], valid, other=0.0).to(tl.float32)
    q = (x / tl.load(SCALE)).to(tl.float8e4nv)
    if STORE_ROW:
        tl.store(ROW + t[:, None] * WIDTH + c[None, :], q, valid)
    if STORE_COLUMN:
        stride = tl.multiple_of(PADDED_T, 32)
        tl.store(
            COLUMN + c[:, None] * stride + t[None, :], tl.trans(q), (c[:, None] < WIDTH) & (t[None, :] < PADDED_T)
        )


def quantize(x, *, row=True, column=False, scale=None):
    """One conversion for both GEMM layouts. Only the transposed reduction axis has zero padding."""
    x = x.contiguous()
    tokens, width = x.shape
    padded = triton.cdiv(tokens, 32) * 32
    if scale is None:
        scale = tensor_scale(x)
    rows = torch.empty_like(x, dtype=torch.float8_e4m3fn) if row else None
    columns = x.new_empty((width, padded), dtype=torch.float8_e4m3fn) if column else None
    _convert[(triton.cdiv(padded, 32), triton.cdiv(width, 128))](
        x,
        rows if row else scale,
        columns if column else scale,
        scale,
        tokens,
        width,
        padded,
        row,
        column,
        32,
        128,
        num_warps=4,
    )
    return (rows, scale), (columns, scale)


def scaled_mm(left, right):
    a, a_scale = left
    b, b_scale = right
    return torch._scaled_mm(a, b.T, scale_a=a_scale, scale_b=b_scale, out_dtype=torch.bfloat16, use_fast_accum=False)


def backward_weight(weight):
    """Transpose the current BF16 weight into the dX GEMM layout."""
    _, (columns, scale) = quantize(weight, row=False, column=True)
    return columns[:, : weight.size(0)], scale


def backward_weight_pair(gate, up, *, scale_multiplier=1.0):
    """Pack aligned gate and up matrices side by side in the dX operand, sharing the scale of their concatenation."""
    rows, width = gate.shape
    if gate.shape != up.shape or rows % 32 or not gate.is_contiguous() or not up.is_contiguous():
        raise ValueError("Paired LFM3 weights require identical contiguous shapes with rows divisible by 32")
    blocks = triton.cdiv(gate.numel(), 4096)
    maxima = gate.new_empty(2 * blocks, dtype=torch.float32)
    _absolute_maximum[(blocks, 2)](gate, maxima, gate.numel(), 4096, up, num_warps=8)
    scale = scale_from_maxima(maxima)
    if scale_multiplier != 1.0:
        scale = scale * scale_multiplier
    columns = gate.new_empty((width, 2 * rows), dtype=torch.float8_e4m3fn)
    _convert[(rows // 32, triton.cdiv(width, 128), 2)](
        gate, scale, columns, scale, rows, width, 2 * rows, False, True, 32, 128, up, num_warps=4
    )
    return columns, scale


class _TensorFP8Linear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, forward_fp8):
        flat = x.reshape(-1, x.size(-1))
        if forward_fp8:
            (xr, scale), (columns, _) = quantize(flat, row=True, column=True)
            (wr, wscale), _ = quantize(weight, row=True, column=False)
            out = scaled_mm((xr, scale), (wr, wscale)).reshape(*x.shape[:-1], weight.size(0))
        else:
            _, (columns, scale) = quantize(flat, row=False, column=True)
            out = F.linear(x, weight)
        ctx.save_for_backward(weight, columns, scale)
        ctx.input_shape = x.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        weight, columns, scale = ctx.saved_tensors
        rows, transposed = quantize(grad.reshape(-1, grad.size(-1)), column=True)
        dx = scaled_mm(rows, backward_weight(weight))
        return dx.reshape(ctx.input_shape), scaled_mm(transposed, (columns, scale)), None


def fp8_linear(x, weight, *, forward_fp8=True):
    """Linear projection with single-pass tensor-scaled FP8 backward and optional FP8 forward."""
    return _TensorFP8Linear.apply(x, weight, forward_fp8)
