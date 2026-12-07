"""BF16 SwiGLU forward with compact saved gates and tensor-core backward for long learner packs."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from torch.nn.functional import linear
from triton.language.extra.cuda.libdevice import rint

from halo.kernels.lfm3.tensor_fp8 import backward_weight, backward_weight_pair, quantize, scale_from_maxima, scaled_mm


@triton.jit
def _product_and_save(G, U, PRODUCT, SAVED, SCALES, T, WIDTH: tl.constexpr, BT: tl.constexpr, GROUP: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    valid = t[:, None] < T
    source = t[:, None] * WIDTH + c[None, :]
    gate = tl.load(G + source, valid, other=0.0).to(tl.float32)
    up = tl.load(U + source, valid, other=0.0).to(tl.float32)
    _store_gate_buffers(gate, up, PRODUCT, SAVED, SCALES, t, c, T, WIDTH, GROUP, tl.program_id(1))


@triton.jit
def _store_gate_buffers(gate, up, PRODUCT, SAVED, SCALES, t, c, T, WIDTH: tl.constexpr, GROUP: tl.constexpr, group):
    valid = t[:, None] < T
    offset = t[:, None] * (2 * WIDTH) + c[None, :]
    if PRODUCT is not None:
        silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
        tl.store(PRODUCT + t[:, None] * WIDTH + c[None, :], silu * up, valid)
    if SAVED is not None:
        sg = tl.maximum(tl.max(tl.abs(gate), 1) / 127.0, 1.0e-20)
        su = tl.maximum(tl.max(tl.abs(up), 1) / 127.0, 1.0e-20)
        base = t * (2 * WIDTH // GROUP) + group
        tl.store(SCALES + base, sg, t < T)
        tl.store(SCALES + base + WIDTH // GROUP, su, t < T)
        tl.store(SAVED + offset, rint(gate / sg[:, None]).to(tl.int8), valid)
        tl.store(SAVED + offset + WIDTH, rint(up / su[:, None]).to(tl.int8), valid)


@triton.jit
def _paired_projections(
    X,
    GATE,
    UP,
    PRODUCT,
    SAVED,
    SCALES,
    T: tl.constexpr,
    WIDTH: tl.constexpr,
    HIDDEN: tl.constexpr,
    BT: tl.constexpr,
    BK: tl.constexpr,
    GROUP: tl.constexpr,
):
    # Visit up to eight token tiles per weight tile to reuse the two weights in L2.
    pid = tl.program_id(0)
    token_tiles = tl.cdiv(T, BT)
    column_tiles = WIDTH // GROUP
    first = pid // (8 * column_tiles) * 8
    count = tl.minimum(token_tiles - first, 8)
    local = pid % (8 * column_tiles)
    group = local // count
    t = (first + local % count) * BT + tl.arange(0, BT)
    c = group * GROUP + tl.arange(0, GROUP)
    k = tl.arange(0, BK)
    inputs = X + t[:, None] * HIDDEN + k[None, :]
    weights = c[:, None] * HIDDEN + k[None, :]
    gate = tl.full((BT, GROUP), 0, tl.float32)
    up = tl.full((BT, GROUP), 0, tl.float32)
    for block in range(HIDDEN // BK):
        x = tl.load(inputs + block * BK, t[:, None] < T, other=0)
        gate = tl.dot(x, tl.trans(tl.load(GATE + weights + block * BK)), gate)
        up = tl.dot(x, tl.trans(tl.load(UP + weights + block * BK)), up)
    _store_gate_buffers(
        gate.to(tl.bfloat16).to(tl.float32),
        up.to(tl.bfloat16).to(tl.float32),
        PRODUCT,
        SAVED,
        SCALES,
        t,
        c,
        T,
        WIDTH,
        GROUP,
        group,
    )


@triton.jit
def _derivatives(
    SAVED,
    SCALES,
    DP,
    DG_MAX,
    P_MAX,
    DG_SCALE,
    P_SCALE,
    DG,
    DG_T,
    P_T,
    T,
    PADDED_T,
    WIDTH: tl.constexpr,
    CONVERT: tl.constexpr,
    BT: tl.constexpr,
    GROUP: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    offset = t[:, None] * (2 * WIDTH) + c[None, :]
    valid = t[:, None] < T
    gate = tl.load(SAVED + offset, valid, other=0.0).to(tl.float32)
    up = tl.load(SAVED + offset + WIDTH, valid, other=0.0).to(tl.float32)
    base = t * (2 * WIDTH // GROUP) + tl.program_id(1)
    gate = (gate * tl.load(SCALES + base, t < T, other=0.0)[:, None]).to(tl.bfloat16).to(tl.float32)
    up = (up * tl.load(SCALES + base + WIDTH // GROUP, t < T, other=0.0)[:, None]).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    dp = tl.load(DP + t[:, None] * WIDTH + c[None, :], valid, other=0.0).to(tl.float32)
    dg = (dp * (silu * (1.0 - sigmoid) + sigmoid) * up).to(tl.bfloat16).to(tl.float32)
    du = (dp * silu).to(tl.bfloat16).to(tl.float32)
    product = (silu.to(tl.bfloat16).to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
    if CONVERT:
        grad_scale = tl.load(DG_SCALE)
        qg = (dg / grad_scale).to(tl.float8e4nv)
        qu = (du / grad_scale).to(tl.float8e4nv)
        qp = (product / tl.load(P_SCALE)).to(tl.float8e4nv)
        tl.store(DG + offset, qg, valid)
        tl.store(DG + offset + WIDTH, qu, valid)
        stride = tl.multiple_of(PADDED_T, 32)
        transposed = c[:, None] * stride + t[None, :]
        tl.store(DG_T + transposed, tl.trans(qg), t[None, :] < PADDED_T)
        tl.store(DG_T + transposed + WIDTH * stride, tl.trans(qu), t[None, :] < PADDED_T)
        tl.store(P_T + transposed, tl.trans(qp), t[None, :] < PADDED_T)
    else:
        part = tl.program_id(0) * (WIDTH // GROUP) + tl.program_id(1)
        tl.store(DG_MAX + part, tl.max(tl.max(tl.maximum(tl.abs(dg), tl.abs(du)), 1), 0))
        tl.store(P_MAX + part, tl.max(tl.max(tl.abs(product), 1), 0))


def _quantized_derivatives(saved, scales, dp):
    tokens, width = dp.shape
    padded = triton.cdiv(tokens, 32) * 32
    grid = (triton.cdiv(padded, 16), width // 128)
    grad_max = dp.new_empty(grid[0] * grid[1], dtype=torch.float32)
    product_max = torch.empty_like(grad_max)
    grad = dp.new_empty((tokens, 2 * width), dtype=torch.float8_e4m3fn)
    grad_t = dp.new_empty((2 * width, padded), dtype=torch.float8_e4m3fn)
    product_t = dp.new_empty((width, padded), dtype=torch.float8_e4m3fn)
    _derivatives[grid](
        saved,
        scales,
        dp,
        grad_max,
        product_max,
        grad_max,
        product_max,
        grad,
        grad_t,
        product_t,
        tokens,
        padded,
        width,
        False,
        16,
        128,
    )
    grad_scale = scale_from_maxima(grad_max)
    product_scale = scale_from_maxima(product_max)
    _derivatives[grid](
        saved,
        scales,
        dp,
        grad_max,
        product_max,
        grad_scale,
        product_scale,
        grad,
        grad_t,
        product_t,
        tokens,
        padded,
        width,
        True,
        16,
        128,
    )
    return (grad, grad_scale), (grad_t, grad_scale), (product_t, product_scale)


def _input_derivative(grad, weight):
    # Long K on Ada dispatches a faster full-accumulation GEMM in shorter row tiles.
    a, sa = grad
    w, sw = weight
    if (w.size(0), a.size(1)) != (2048, 15360) or a.size(0) <= 4096:
        return scaled_mm(grad, weight)
    result = a.new_empty((a.size(0), w.size(0)), dtype=torch.bfloat16)
    for start in range(0, a.size(0), 4096):
        rows = slice(start, start + 4096)
        torch.ops.aten._scaled_mm.out(
            a[rows], w.T, sa, sw, out_dtype=torch.bfloat16, use_fast_accum=False, out=result[rows]
        )
    return result


def _gate_buffers(flat, gate_weight, up_weight, *, product_needed, save_gates, fused=False):
    tokens = flat.size(0)
    width, hidden = gate_weight.shape
    if not fused:
        gate = linear(flat, gate_weight)
        up = linear(flat, up_weight)
    product = flat.new_empty((tokens, width)) if product_needed else None
    saved = flat.new_empty((tokens, 2 * width), dtype=torch.int8) if save_gates else None
    scales = flat.new_empty((tokens, 2 * width // 128), dtype=torch.float32) if save_gates else None
    if fused:
        _paired_projections[(triton.cdiv(tokens, 64) * (width // 128),)](
            flat.contiguous(),
            gate_weight,
            up_weight,
            product,
            saved,
            scales,
            tokens,
            width,
            hidden,
            64,
            32 if hidden % 32 == 0 else 16,
            128,
            num_warps=4,
            num_stages=3,
        )
    else:
        _product_and_save[(triton.cdiv(tokens, 16), width // 128)](
            gate, up, product, saved, scales, tokens, width, 16, 128
        )
    return product, saved, scales


class _SwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate_weight, up_weight, down_weight, retain, fused_gate_up):
        flat = x.reshape(-1, x.size(-1))
        product, saved, scales = _gate_buffers(
            flat, gate_weight, up_weight, product_needed=True, save_gates=retain, fused=fused_gate_up
        )
        if retain:
            _, (input_t, input_scale) = quantize(flat, row=False, column=True)
            ctx.save_for_backward(gate_weight, up_weight, down_weight, input_t, input_scale, saved, scales)
        else:
            ctx.save_for_backward(gate_weight, up_weight, down_weight, flat)
        ctx.fused_gate_up = fused_gate_up
        ctx.retain = retain
        return linear(product, down_weight).reshape_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        gate, up, down, *activations = ctx.saved_tensors
        if ctx.retain:
            input_t, input_scale, saved, scales = activations
        else:
            (flat,) = activations
            _, saved, scales = _gate_buffers(
                flat, gate, up, product_needed=False, save_gates=True, fused=ctx.fused_gate_up
            )
            _, (input_t, input_scale) = quantize(flat, row=False, column=True)
        dy, dy_t = quantize(upstream.reshape(-1, upstream.size(-1)), column=True)
        dp = scaled_mm(dy, backward_weight(down))
        del dy
        dg, dg_t, product_t = _quantized_derivatives(saved, scales, dp)
        del dp
        down_grad = scaled_mm(dy_t, product_t)
        del dy_t, product_t
        dx = _input_derivative(dg, backward_weight_pair(gate, up))
        del dg
        gate_grad, up_grad = scaled_mm(dg_t, (input_t, input_scale)).chunk(2)
        return dx.reshape_as(upstream), gate_grad, up_grad, down_grad, None, None


def compact_swiglu(x, gate, up, down, *, retain=True, fused_gate_up=False):
    return _SwiGLU.apply(x, gate, up, down, retain, fused_gate_up)
