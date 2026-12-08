"""Full-vocabulary SFT loss with tiled log-sum-exp and FP8 gradient layouts."""

import torch
import triton
import triton.language as tl
from liger_kernel.ops.fused_linear_cross_entropy import fused_linear_cross_entropy_backward

from halo.kernels.lfm3 import nvfp4
from halo.kernels.lfm3 import tensor_fp8 as fp
from halo.kernels.lfm3.ada import block_scaling as blocks
from halo.kernels.lfm3.ada.matmul import pack, product


@triton.jit
def _stats(X, M, S, ARGMAX, V: tl.constexpr, C: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    j = block * C + tl.arange(0, C)
    x = tl.load(X + row * V + j, j < V, other=-float("inf")).to(tl.float32)
    mx = tl.max(x, 0)
    offs = row * tl.cdiv(V, C) + block
    tl.store(M + offs, mx)
    tl.store(S + offs, tl.sum(tl.exp(x - mx), 0))
    tl.store(ARGMAX + offs, tl.min(tl.where(x == mx, j, 2147483647), 0))


@triton.jit
def _reduce(
    X,
    M,
    S,
    ARGMAX,
    TARGET,
    COUNT,
    LSE,
    LOSS,
    ACC,
    V: tl.constexpr,
    PARTS: tl.constexpr,
    B: tl.constexpr,
    IGNORE: tl.constexpr,
):
    r = tl.program_id(0)
    j = tl.arange(0, B)
    off = r * PARTS + j
    mx = tl.load(M + off, j < PARTS, other=-float("inf"))
    top = tl.max(mx, 0)
    sm = tl.load(S + off, j < PARTS, other=0.0)
    lse = tl.log(tl.sum(sm * tl.exp(mx - top), 0)) + top
    tgt = tl.load(TARGET + r)
    score = tl.load(X + r * V + tgt, tgt != IGNORE, other=0.0).to(tl.float32)
    ids = tl.load(ARGMAX + off, j < PARTS, other=2147483647)
    pred = tl.min(tl.where(mx == top, ids, 2147483647), 0)
    tl.store(LSE + r, lse)
    tl.store(LOSS + r, tl.where(tgt == IGNORE, 0.0, (lse - score) / tl.load(COUNT)))
    tl.store(ACC + r, ((tgt != IGNORE) & (pred == tgt)).to(tl.float32))


@triton.jit
def _grad(
    X,
    LSE,
    TARGET,
    COUNT,
    SG,
    R,
    CT,
    SCT,
    START,
    ROWS: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    IGNORE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
    NVS=None,
    NV: tl.constexpr = False,
):
    i = tl.program_id(0) * BT + tl.arange(0, BT)
    j = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (i[:, None] < ROWS) & (j[None, :] < V)
    x = tl.load(X + i[:, None] * V + j[None, :], mask, other=0.0).to(tl.float32)
    target = tl.load(TARGET + i, i < ROWS, other=IGNORE)
    lse = tl.load(LSE + i, i < ROWS, other=0.0)
    g = tl.where(
        target[:, None] == IGNORE,
        0.0,
        (tl.exp(x - lse[:, None]) - (target[:, None] == j[None, :]).to(tl.float32)) / tl.load(COUNT),
    )
    q = tl.clamp(tl.div_rn(g.to(tl.bfloat16).to(tl.float32), tl.load(SG)), -448.0, 448.0).to(tl.float8e4nv)
    tl.store(R + i[:, None] * V + j[None, :], q, mask)
    if SCT is not None:
        g = g.to(tl.bfloat16).to(tl.float32)
        scale = tl.maximum(tl.max(tl.max(tl.abs(g), 1), 0) / 20.0, 1.0e-20)
        q = (g / scale).to(tl.float8e4nv)
        tl.store(SCT + tl.program_id(1) * (T // 128) + START // 128 + tl.program_id(0), scale)
    if NV:
        scaled = g.to(tl.bfloat16).to(tl.float32) * (tl.load(COUNT) * 1024.0)
        nvfp4.pack_tile(tl.trans(scaled), CT, NVS, j.to(tl.int64), i + START, T, BC, BT)
    else:
        tl.store(CT + j[:, None].to(tl.int64) * T + START + i[None, :], tl.trans(q), tl.trans(mask))


@triton.jit
def _grad_nv4_both(
    X,
    LSE,
    TARGET,
    COUNT,
    R_Q,
    R_S,
    CT_Q,
    CT_S,
    START,
    ROWS: tl.constexpr,
    V: tl.constexpr,
    T: tl.constexpr,
    IGNORE: tl.constexpr,
    BT: tl.constexpr,
    BC: tl.constexpr,
):
    i = tl.program_id(0) * BT + tl.arange(0, BT)
    j = tl.program_id(1) * BC + tl.arange(0, BC)
    mask = (i[:, None] < ROWS) & (j[None, :] < V)
    x = tl.load(X + i[:, None] * V + j[None, :], mask, other=0.0).to(tl.float32)
    target = tl.load(TARGET + i, i < ROWS, other=IGNORE)
    lse = tl.load(LSE + i, i < ROWS, other=0.0)
    cnt = tl.load(COUNT)
    g = tl.where(
        target[:, None] == IGNORE,
        0.0,
        (tl.exp(x - lse[:, None]) - (target[:, None] == j[None, :]).to(tl.float32)) / cnt,
    )
    scaled = g.to(tl.bfloat16).to(tl.float32) * (cnt * 1024.0)
    nvfp4.pack_tile(scaled, R_Q, R_S, i, j, V, BT, BC, True)
    nvfp4.pack_tile(tl.trans(scaled), CT_Q, CT_S, j.to(tl.int64), i + START, T, BC, BT, True)


def head_loss(x, w, target, block_dw, cached_weight, ignore=-100, chunk=1024, *, use_nvfp4=False):
    t, h = x.shape
    v = w.size(0)
    if (
        t % 128
        or h % 128
        or v % 128
        or chunk <= 0
        or chunk % 128
        or w.shape[1] != h
        or x.dtype != torch.bfloat16
        or w.dtype != x.dtype
        or target.shape != (t,)
        or target.dtype != torch.long
    ):
        raise ValueError("Ada head loss requires aligned BF16 matrices and one integer target per token")
    torch._assert_async(((target == ignore) | ((target >= 0) & (target < v))).all(), "Invalid vocabulary target")
    count = target.ne(ignore).sum().float()
    sg = (1.0 / 448.0) / count.reshape(1)
    if use_nvfp4:
        qa = cached_weight[0] if cached_weight is not None else pack(w, row=True, column=False)[0]
        qb = nvfp4.pack_transposed(w, 64.0)
        inv_cnt_scale = (1.0 / (count * 1024.0)).reshape(1)
        one_scale, _, inv_w_scale = nvfp4.backward_scales(x.device)
    else:
        qa, qb = cached_weight if cached_weight is not None else pack(w, row=True, column=True)
    logits = x.new_empty((min(chunk, t), v))
    trans, nvscales = nvfp4.buffers(x, v, t) if use_nvfp4 else (x.new_empty((v, t), dtype=torch.float8_e4m3fn), None)
    scales = x.new_empty((v // 128, t // 128), dtype=torch.float32) if block_dw else None
    dx = torch.empty_like(x)
    dw = torch.empty_like(w)
    loss = x.new_empty(t, dtype=torch.float32)
    accuracy = torch.empty_like(loss)
    for start in range(0, t, chunk):
        end = min(t, start + chunk)
        m = end - start
        z = logits[:m]
        product(pack(x[start:end])[0], qa, z)
        stats_c = 4096 if use_nvfp4 and v >= 8192 else 1024
        parts = triton.cdiv(v, stats_c)
        mx = x.new_empty((m, parts), dtype=torch.float32)
        total = torch.empty_like(mx)
        ids = mx.new_empty(mx.shape, dtype=torch.int32)
        lse = loss.new_empty(m)
        _stats[(m, parts)](z, mx, total, ids, v, stats_c, num_warps=8 if stats_c >= 2048 else 4)
        _reduce[(m,)](
            z,
            mx,
            total,
            ids,
            target[start:end],
            count,
            lse,
            loss[start:end],
            accuracy[start:end],
            v,
            parts,
            triton.next_power_of_2(parts),
            ignore,
        )
        if use_nvfp4:
            rq, rs = nvfp4.buffers(z, m, v)
            _grad_nv4_both[(triton.cdiv(m, 64), triton.cdiv(v, 64))](
                z, lse, target[start:end], count, rq, rs, trans, nvscales, start, m, v, t, ignore, 64, 64, num_warps=4
            )
            dx[start:end] = nvfp4.scaled_product((rq, rs), qb, inv_cnt_scale, inv_w_scale)
            del rq, rs
        else:
            dg = z.new_empty(z.shape, dtype=torch.float8_e4m3fn)
            bt = 128 if block_dw else 16
            _grad[(triton.cdiv(m, bt), triton.cdiv(v, 128))](
                z,
                lse,
                target[start:end],
                count,
                sg,
                dg,
                trans,
                scales,
                start,
                m,
                v,
                t,
                ignore,
                bt,
                128,
                nvscales,
                use_nvfp4,
                num_warps=8 if block_dw else 4,
            )
            product((dg, sg), qb, dx[start:end])
            del dg
    if use_nvfp4:
        dw = nvfp4.scaled_product((trans, nvscales), nvfp4.pack_transposed(x), inv_cnt_scale, one_scale)
    elif block_dw:
        xt, sx = blocks.pack(x, row=False, column=True)[1]
        blocks.block_product((trans, scales), (xt, sx), dw)
    else:
        xt, sx = fp.quantize(x, row=False, column=True)[1]
        torch.ops.aten._scaled_mm.out(trans, xt.T, sg, sx, out_dtype=torch.bfloat16, use_fast_accum=False, out=dw)
    return loss.sum(), accuracy.sum() / count, dx, dw


class VocabularyLoss(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, labels, block_dw, cached_weight, use_nvfp4=False):
        loss, accuracy, dx, dw = head_loss(
            x, w, labels, block_dw, cached_weight, chunk=4096 if use_nvfp4 else 1024, use_nvfp4=use_nvfp4
        )
        ctx.save_for_backward(dx, dw)
        ctx.mark_non_differentiable(accuracy)
        return loss, accuracy

    @staticmethod
    def backward(ctx, upstream, _accuracy):
        dx, dw = ctx.saved_tensors
        dx, dw, _ = fused_linear_cross_entropy_backward(upstream, dx, dw, None)
        return (dx, dw, None, None, None, None)[: len(ctx.needs_input_grad)]
