"""INT4 gate retention and tensor-scaled LFM3 MLP projections on Ada."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import rint

from halo.kernels.lfm3 import tensor_fp8 as fp
from halo.kernels.lfm3.ada.matmul import pack, product


@triton.jit
def _store_gate_buffers(gate, up, PRODUCT, SAVED, SCALES, t, c, WIDTH: tl.constexpr, GROUP: tl.constexpr, group):
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    activation = (silu * up).to(tl.bfloat16).to(tl.float32)
    tl.store(PRODUCT + t[:, None] * WIDTH + c[None, :], tl.clamp(activation * 4.0, -448.0, 448.0))
    sg = tl.maximum(tl.max(tl.abs(gate), 1) / 7.0, 1.0e-20)
    su = tl.maximum(tl.max(tl.abs(up), 1) / 7.0, 1.0e-20)
    base = t * (2 * WIDTH // GROUP) + group
    tl.store(SCALES + base, sg)
    tl.store(SCALES + base + WIDTH // GROUP, su)
    gq = rint(gate / sg[:, None]).to(tl.int8)
    uq = rint(up / su[:, None]).to(tl.int8)
    tl.store(SAVED + t[:, None] * WIDTH + c[None, :], (gq.to(tl.uint8) & 15) | (uq.to(tl.uint8) << 4))


@triton.jit
def _paired_projections(
    X,
    GATE,
    UP,
    SX,
    SG,
    SU,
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
        x = tl.load(inputs + block * BK)
        g = tl.load(GATE + weights + block * BK)
        u = tl.load(UP + weights + block * BK)
        gate += tl.dot(x, tl.trans(g), out_dtype=tl.float16).to(tl.float32)
        up += tl.dot(x, tl.trans(u), out_dtype=tl.float16).to(tl.float32)
    gate *= tl.load(SX) * tl.load(SG)
    up *= tl.load(SX) * tl.load(SU)
    _store_gate_buffers(
        gate.to(tl.bfloat16).to(tl.float32),
        up.to(tl.bfloat16).to(tl.float32),
        PRODUCT,
        SAVED,
        SCALES,
        t,
        c,
        WIDTH,
        GROUP,
        group,
    )


@triton.jit
def _derivatives(
    SAVED,
    SCALES,
    DP,
    DG_SCALE,
    P_SCALE,
    DG,
    DG_T,
    P_T,
    T,
    PADDED_T,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    GROUP: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    c = tl.program_id(1) * GROUP + tl.arange(0, GROUP)
    offset = t[:, None] * (2 * WIDTH) + c[None, :]
    valid = t[:, None] < T
    pair = tl.load(SAVED + t[:, None] * WIDTH + c[None, :], valid, other=0)
    gate = ((pair << 4).to(tl.int8) >> 4).to(tl.float32)
    up = (pair.to(tl.int8) >> 4).to(tl.float32)
    base = t * (2 * WIDTH // GROUP) + tl.program_id(1)
    gate = (gate * tl.load(SCALES + base, t < T, other=0.0)[:, None]).to(tl.bfloat16).to(tl.float32)
    up = (up * tl.load(SCALES + base + WIDTH // GROUP, t < T, other=0.0)[:, None]).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    dp = tl.load(DP + t[:, None] * WIDTH + c[None, :], valid, other=0.0).to(tl.float32)
    dg = (dp * (silu * (1.0 - sigmoid) + sigmoid) * up).to(tl.bfloat16).to(tl.float32)
    du = (dp * silu).to(tl.bfloat16).to(tl.float32)
    product = (silu.to(tl.bfloat16).to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
    grad_scale = tl.load(DG_SCALE)
    qg = tl.clamp(dg / grad_scale, -14.0, 14.0).to(tl.float8e4nv)
    qu = tl.clamp(du / grad_scale, -14.0, 14.0).to(tl.float8e4nv)
    qp = tl.clamp(product / tl.load(P_SCALE), -14.0, 14.0).to(tl.float8e4nv)
    tl.store(DG + offset, qg, valid)
    tl.store(DG + offset + WIDTH, qu, valid)
    stride = tl.multiple_of(PADDED_T, 32)
    transposed = c[:, None] * stride + t[None, :]
    tl.store(DG_T + transposed, tl.trans(qg), t[None, :] < PADDED_T)
    tl.store(DG_T + transposed + WIDTH * stride, tl.trans(qu), t[None, :] < PADDED_T)
    tl.store(P_T + transposed, tl.trans(qp), t[None, :] < PADDED_T)


def packed_swiglu_scales(weight):
    """Fixed E4M3 scales for the gated activation and its reconstruction during backward."""
    return weight.new_tensor([0.25], dtype=torch.float32), weight.new_tensor([8.0], dtype=torch.float32)


class PackedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, down, product_scale, derivative_scale):
        flat = x.reshape(-1, x.size(-1))
        t, h = flat.shape
        n = gate.size(0)
        if t % 128 or h % 128 or n % 128:
            raise ValueError("Ada SwiGLU requires token and projection dimensions divisible by 128")
        values = flat.new_empty((t, n), dtype=torch.uint8)
        scales = flat.new_empty((t, 2 * n // 128), dtype=torch.float32)
        prod = flat.new_empty((t, n), dtype=torch.float8_e4m3fn)
        xq, sx = pack(flat)[0]
        gq, sg = pack(gate)[0]
        uq, su = pack(up)[0]
        _paired_projections[(t // 64 * (n // 128),)](
            xq, gq, uq, sx, sg, su, prod, values, scales, t, n, h, 64, 64, 128, num_warps=4, num_stages=3
        )
        xt, xscale = pack(flat, row=False, column=True)[1]
        ctx.save_for_backward(gate, up, down, xt, xscale, values, scales, derivative_scale)
        return fp.scaled_mm((prod, product_scale), fp.quantize(down)[0]).reshape_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        gate, up, down, xt, xscale, values, scales, ps = ctx.saved_tensors
        dy, dyt = pack(upstream.reshape(-1, upstream.size(-1)), column=True)
        dp = product(dy, pack(down, row=False, column=True)[1])
        del dy
        t, n = dp.shape
        gs = fp.tensor_scale(dp) * 128.0
        grad = dp.new_empty((t, 2 * n), dtype=torch.float8_e4m3fn)
        gt = dp.new_empty((2 * n, t), dtype=torch.float8_e4m3fn)
        pt = dp.new_empty((n, t), dtype=torch.float8_e4m3fn)
        _derivatives[(t // 32, n // 128)](values, scales, dp, gs, ps, grad, gt, pt, t, t, n, 32, 128)
        del dp
        dw_down = product(dyt, (pt, ps))
        del dyt, pt
        dx = product((grad, gs), fp.backward_weight_pair(gate, up, scale_multiplier=32.0))
        del grad
        dw_gate, dw_up = product((gt, gs), (xt, xscale)).chunk(2)
        return dx.reshape_as(upstream), dw_gate, dw_up, dw_down, None, None
