"""INT4 gate retention and tensor-scaled LFM3 MLP projections on Ada."""

import torch
import triton
import triton.language as tl
from torch.autograd.function import once_differentiable
from triton.language.extra.cuda.libdevice import rint
from triton.tools.tensor_descriptor import TensorDescriptor

from halo.kernels.lfm3 import nvfp4
from halo.kernels.lfm3 import tensor_fp8 as fp
from halo.kernels.lfm3.ada.matmul import pack, product


@triton.jit
def _scaled_gate_product(gate, up):
    silu = (gate * tl.sigmoid(gate)).to(tl.bfloat16).to(tl.float32)
    activation = (silu * up).to(tl.bfloat16).to(tl.float32)
    return tl.clamp(activation * 4.0, -448.0, 448.0)


@triton.jit
def _store_gate_buffers(
    gate,
    up,
    PRODUCT,
    SAVED,
    SCALES,
    t,
    c,
    WIDTH: tl.constexpr,
    GROUP: tl.constexpr,
    group,
    SAVE_GATES: tl.constexpr = False,
):
    tl.store(PRODUCT + t[:, None] * WIDTH + c[None, :], _scaled_gate_product(gate, up))
    if SAVE_GATES:
        tl.store(SAVED + t[:, None] * (2 * WIDTH) + c[None, :], gate)
        tl.store(SAVED + t[:, None] * (2 * WIDTH) + WIDTH + c[None, :], up)
    else:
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
    SAVE_GATES: tl.constexpr = False,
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
        if SAVE_GATES:
            gate = tl.dot(x, tl.trans(g), gate)
            up = tl.dot(x, tl.trans(u), up)
        else:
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
        SAVE_GATES,
    )


@triton.jit
def _interleave_weights(G, U, SG, SU, OUT, H: tl.constexpr, BC: tl.constexpr, BLOCK: tl.constexpr):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    side = tl.program_id(1)
    if side == 0:
        value = tl.load(G + index).to(tl.float32) / tl.load(SG)
    else:
        value = tl.load(U + index).to(tl.float32) / tl.load(SU)
    # Each output tile contains BC gate rows followed by their corresponding up rows.
    tile = H * BC
    destination = (index // tile * 2 + side) * tile + index % tile
    tl.store(OUT + destination, value.to(tl.float8e4nv))


@triton.jit
def _joint_projection(
    X,
    W,
    SX,
    SG,
    SU,
    PRODUCT,
    SAVED,
    T: tl.constexpr,
    N: tl.constexpr,
    H: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    BK: tl.constexpr,
):
    pid = tl.program_id(0)
    columns = N // BC
    first = pid // (4 * columns) * 4
    count = tl.minimum(T // BT - first, 4)
    local = pid % (4 * columns)
    row = (first + local % count) * BT
    col = local // count * BC
    acc = tl.full((BT, 2 * BC), 0, tl.float32)
    for k in range(H // BK):
        x = X.load([row, k * BK])
        w = W.load([col * 2, k * BK])
        acc = tl.dot(x, tl.trans(w), acc, max_num_imprecise_acc=BK)
    gate, up = tl.split(tl.permute(tl.reshape(acc, (BT, 2, BC)), (0, 2, 1)))
    gate = (gate * (tl.load(SX) * tl.load(SG))).to(tl.bfloat16).to(tl.float32)
    up = (up * (tl.load(SX) * tl.load(SU))).to(tl.bfloat16).to(tl.float32)
    PRODUCT.store([row, col], _scaled_gate_product(gate, up).to(tl.float8e4nv))
    SAVED.store([row, col], gate.to(tl.float8e4nv))
    SAVED.store([row, col + N], up.to(tl.float8e4nv))


def _joined_gate_up(x, gate, up, sx, product, saved):
    tokens, hidden = x.shape
    width = gate.size(0)
    bt, bc, bk = 128, 64, 64
    sg, su = fp.tensor_scale(gate) * 32.0, fp.tensor_scale(up) * 32.0
    weight = x.new_empty((2 * width, hidden))
    _interleave_weights[(gate.numel() // 2048, 2)](gate, up, sg, su, weight, hidden, bc, 2048)
    desc = TensorDescriptor.from_tensor
    _joint_projection[(tokens // bt * (width // bc),)](
        desc(x, [bt, bk]),
        desc(weight, [2 * bc, bk]),
        sx,
        sg,
        su,
        desc(product, [bt, bc]),
        desc(saved, [bt, bc]),
        tokens,
        width,
        hidden,
        bt,
        bc,
        bk,
        num_warps=4,
        num_stages=3,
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
    PADDED_T: tl.constexpr,
    WIDTH: tl.constexpr,
    BT: tl.constexpr,
    GROUP: tl.constexpr,
    DX_SCALES=None,
    GATE_SCALES=None,
    DOWN_SCALES=None,
    NVFP4: tl.constexpr = False,
):
    token_tile = tl.program_id(1) if NVFP4 else tl.program_id(0)
    group = tl.program_id(0) if NVFP4 else tl.program_id(1)
    t = token_tile * BT + tl.arange(0, BT)
    c = group * GROUP + tl.arange(0, GROUP)
    offset = t[:, None] * (2 * WIDTH) + c[None, :]
    valid = t[:, None] < T
    if NVFP4:
        gate = tl.load(SAVED + offset, valid, other=0.0).to(tl.float32)
        up = tl.load(SAVED + offset + WIDTH, valid, other=0.0).to(tl.float32)
    else:
        pair = tl.load(SAVED + t[:, None] * WIDTH + c[None, :], valid, other=0)
        gate = ((pair << 4).to(tl.int8) >> 4).to(tl.float32)
        up = (pair.to(tl.int8) >> 4).to(tl.float32)
        base = t * (2 * WIDTH // GROUP) + group
        gate = (gate * tl.load(SCALES + base, t < T, other=0.0)[:, None]).to(tl.bfloat16).to(tl.float32)
        up = (up * tl.load(SCALES + base + WIDTH // GROUP, t < T, other=0.0)[:, None]).to(tl.bfloat16).to(tl.float32)
    sigmoid = tl.sigmoid(gate)
    silu = gate * sigmoid
    dp = tl.load(DP + t[:, None] * WIDTH + c[None, :], valid, other=0.0).to(tl.float32)
    dg = (dp * (silu * (1.0 - sigmoid) + sigmoid) * up).to(tl.bfloat16).to(tl.float32)
    du = (dp * silu).to(tl.bfloat16).to(tl.float32)
    product = (silu.to(tl.bfloat16).to(tl.float32) * up).to(tl.bfloat16).to(tl.float32)
    if NVFP4:
        nvfp4.pack_tile(dg * 65536.0, DG, DX_SCALES, t, c, 2 * WIDTH, BT, GROUP, True)
        nvfp4.pack_tile(du * 65536.0, DG, DX_SCALES, t, c + WIDTH, 2 * WIDTH, BT, GROUP, True)
        nvfp4.pack_tile(tl.trans(dg * 65536.0), DG_T, GATE_SCALES, c, t, PADDED_T, GROUP, BT, True)
        nvfp4.pack_tile(tl.trans(du * 65536.0), DG_T, GATE_SCALES, c + WIDTH, t, PADDED_T, GROUP, BT, True)
        nvfp4.pack_tile(tl.trans(product), P_T, DOWN_SCALES, c, t, PADDED_T, GROUP, BT, True)
    else:
        grad_scale = tl.load(DG_SCALE)
        qg = tl.clamp(dg / grad_scale, -14.0, 14.0).to(tl.float8e4nv)
        qu = tl.clamp(du / grad_scale, -14.0, 14.0).to(tl.float8e4nv)
        qp = tl.clamp(product / tl.load(P_SCALE), -14.0, 14.0).to(tl.float8e4nv)
        tl.store(DG + offset, qg, valid)
        tl.store(DG + offset + WIDTH, qu, valid)
        stride = PADDED_T
        transposed = c[:, None] * stride + t[None, :]
        tl.store(DG_T + transposed, tl.trans(qg), t[None, :] < PADDED_T)
        tl.store(DG_T + transposed + WIDTH * stride, tl.trans(qu), t[None, :] < PADDED_T)
        tl.store(P_T + transposed, tl.trans(qp), t[None, :] < PADDED_T)


def packed_swiglu_scales(weight, *, use_nvfp4=False):
    """Allocate the activation scale and the backward multipliers once on the weight device."""
    backward = [8.0, 1.0, 1.0 / 65536.0, 1.0 / 64.0] if use_nvfp4 else [8.0]
    return weight.new_tensor([0.25], dtype=torch.float32), weight.new_tensor(backward, dtype=torch.float32)


class PackedSwiGLU(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate, up, down, product_scale, derivative_scale, use_nvfp4=False, joined=False):
        flat = x.reshape(-1, x.size(-1))
        t, h = flat.shape
        n = gate.size(0)
        if t % 128 or h % 128 or n % 128:
            raise ValueError("Ada SwiGLU requires token and projection dimensions divisible by 128")
        values = (
            flat.new_empty((t, 2 * n), dtype=torch.float8_e4m3fn)
            if use_nvfp4
            else flat.new_empty((t, n), dtype=torch.uint8)
        )
        scales = derivative_scale if use_nvfp4 else flat.new_empty((t, 2 * n // 128), dtype=torch.float32)
        prod = flat.new_empty((t, n), dtype=torch.float8_e4m3fn)
        if use_nvfp4:
            (xq, sx), (xt, xscale) = nvfp4.pack_mixed(flat, fp.tensor_scale(flat) * 32.0)
        else:
            xq, sx = pack(flat)[0]
        if joined:
            if not use_nvfp4:
                raise ValueError("Joined gate/up requires the NVFP4 backward path")
            _joined_gate_up(xq, gate, up, sx, prod, values)
        else:
            gq, sg = pack(gate)[0]
            uq, su = pack(up)[0]
            bt, bc = (128, 64) if use_nvfp4 else (64, 128)
            _paired_projections[(t // bt * (n // bc),)](
                xq, gq, uq, sx, sg, su, prod, values, scales, t, n, h, bt, 64, bc, use_nvfp4, num_warps=4, num_stages=3
            )
        ctx.joined = joined
        ctx.use_nvfp4 = use_nvfp4
        if not use_nvfp4:
            xt, xscale = pack(flat, row=False, column=True)[1]
        ctx.save_for_backward(gate, up, down, xt, xscale, values, scales, derivative_scale)
        dw_q, dw_s = fp.quantize(down)[0]
        return torch._scaled_mm(
            prod, dw_q.T, scale_a=product_scale, scale_b=dw_s, out_dtype=torch.bfloat16, use_fast_accum=use_nvfp4
        ).reshape_as(x)

    @staticmethod
    @once_differentiable
    def backward(ctx, upstream):
        gate, up, down, xt, xscale, values, scales, ps = ctx.saved_tensors
        flat = upstream.reshape(-1, upstream.size(-1))
        if ctx.use_nvfp4:
            flat = flat.contiguous()
            dy_nv, dyt = nvfp4.pack_both(flat, 65536.0)
            dp = nvfp4.scaled_product(dy_nv, nvfp4.pack_transposed(down, 64.0), ps[2:3], ps[3:4])
            del dy_nv
        else:
            dy, dyt = pack(flat, column=True)
            dp = product(dy, pack(down, row=False, column=True)[1])
            del dy
        t, n = dp.shape
        if ctx.use_nvfp4:
            grad = nvfp4.buffers(dp, t, 2 * n)
            gate_columns = nvfp4.buffers(dp, 2 * n, t)
            down_columns = nvfp4.buffers(dp, n, t)
            bt, bc = (64, 32) if ctx.joined else (32, 64)
            _derivatives[(n // bc, t // bt)](
                values,
                scales,
                dp,
                ps,
                ps,
                grad[0],
                gate_columns[0],
                down_columns[0],
                t,
                t,
                n,
                bt,
                bc,
                grad[1],
                gate_columns[1],
                down_columns[1],
                True,
                num_warps=4,
            )
            del dp
            # Undo the gradient and gate packing multipliers inside the matrix multiply.
            one, grad_scale, gate_scale = ps[1:2], ps[2:3], ps[3:4]
            dw_down = nvfp4.scaled_product(dyt, down_columns, grad_scale, one)
            del dyt, down_columns
            dx = nvfp4.scaled_product(grad, nvfp4.pack_gate_up(gate, up), grad_scale, gate_scale)
            del grad
            dw_gate, dw_up = nvfp4.scaled_product(gate_columns, (xt, xscale), grad_scale, one).chunk(2)
        else:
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
        grads = (dx.reshape_as(upstream), dw_gate, dw_up, dw_down, None, None, None, None)
        return grads[: len(ctx.needs_input_grad)]
