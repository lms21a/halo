"""Packed LFM3 attention: FP8/NVFP4 projections, fused QKV norm+RoPE, varlen FlashAttention-2 and fused head gating."""

import sys
from functools import partial

import torch
import triton
import triton.language as tl
from torch import nn
from torch.autograd.function import once_differentiable
from torch.nn import functional as F
from transformers.modeling_outputs import BaseModelOutputWithPast
from triton.language.extra.cuda.libdevice import rsqrt

from halo.kernels.lfm3 import nvfp4
from halo.kernels.lfm3.residual_norm import add_final_norm, sandwich_final_norm


@triton.jit
def _qkv_norm_rope_fwd(
    JOINED,
    WQ,
    WK,
    COS,
    SIN,
    Q_OUT,
    K_OUT,
    V_OUT,
    RSTD_Q,
    RSTD_K,
    T,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
    EPS_Q: tl.constexpr,
    EPS_K: tl.constexpr,
    BT: tl.constexpr,
    UPCAST: tl.constexpr,
):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    col = tl.arange(0, 64)
    valid = t < T
    total_h: tl.constexpr = HQ + HK + HV
    jbase = t[:, None].to(tl.int64) * (total_h * 128) + h * 128
    x0 = tl.load(JOINED + jbase + col[None, :], valid[:, None], other=0.0)
    x1 = tl.load(JOINED + jbase + 64 + col[None, :], valid[:, None], other=0.0)
    if h >= HQ + HK:
        vh = h - HQ - HK
        vbase = (t[:, None].to(tl.int64) * HV + vh) * 128
        tl.store(V_OUT + vbase + col[None, :], x0, valid[:, None])
        tl.store(V_OUT + vbase + 64 + col[None, :], x1, valid[:, None])
        return
    x0f = x0.to(tl.float32)
    x1f = x1.to(tl.float32)
    sq = tl.sum(x0f * x0f + x1f * x1f, 1)
    cs_base = t[:, None].to(tl.int64) * 128
    c1 = tl.load(COS + cs_base + col[None, :], valid[:, None], other=0.0).to(tl.float32)
    s1 = tl.load(SIN + cs_base + col[None, :], valid[:, None], other=0.0).to(tl.float32)
    c2 = tl.load(COS + cs_base + 64 + col[None, :], valid[:, None], other=0.0).to(tl.float32)
    s2 = tl.load(SIN + cs_base + 64 + col[None, :], valid[:, None], other=0.0).to(tl.float32)
    if h < HQ:
        inv = rsqrt(sq * (1.0 / 128.0) + EPS_Q)
        tl.store(RSTD_Q + t.to(tl.int64) * HQ + h, inv, valid)
        w0 = tl.load(WQ + col).to(tl.float32)
        w1 = tl.load(WQ + 64 + col).to(tl.float32)
        n0 = ((x0f * inv[:, None]).to(tl.bfloat16).to(tl.float32) * w0[None, :]).to(tl.bfloat16).to(tl.float32)
        n1 = ((x1f * inv[:, None]).to(tl.bfloat16).to(tl.float32) * w1[None, :]).to(tl.bfloat16).to(tl.float32)
        if UPCAST:
            o0 = n0 * c1 - n1 * s1
            o1 = n1 * c2 + n0 * s2
        else:
            o0 = (n0 * c1).to(tl.bfloat16).to(tl.float32) - (n1 * s1).to(tl.bfloat16).to(tl.float32)
            o1 = (n1 * c2).to(tl.bfloat16).to(tl.float32) + (n0 * s2).to(tl.bfloat16).to(tl.float32)
        qbase = (t[:, None].to(tl.int64) * HQ + h) * 128
        tl.store(Q_OUT + qbase + col[None, :], o0.to(tl.bfloat16), valid[:, None])
        tl.store(Q_OUT + qbase + 64 + col[None, :], o1.to(tl.bfloat16), valid[:, None])
    else:
        kh = h - HQ
        inv = rsqrt(sq * (1.0 / 128.0) + EPS_K)
        tl.store(RSTD_K + t.to(tl.int64) * HK + kh, inv, valid)
        w0 = tl.load(WK + col).to(tl.float32)
        w1 = tl.load(WK + 64 + col).to(tl.float32)
        n0 = ((x0f * inv[:, None]).to(tl.bfloat16).to(tl.float32) * w0[None, :]).to(tl.bfloat16).to(tl.float32)
        n1 = ((x1f * inv[:, None]).to(tl.bfloat16).to(tl.float32) * w1[None, :]).to(tl.bfloat16).to(tl.float32)
        if UPCAST:
            o0 = n0 * c1 - n1 * s1
            o1 = n1 * c2 + n0 * s2
        else:
            o0 = (n0 * c1).to(tl.bfloat16).to(tl.float32) - (n1 * s1).to(tl.bfloat16).to(tl.float32)
            o1 = (n1 * c2).to(tl.bfloat16).to(tl.float32) + (n0 * s2).to(tl.bfloat16).to(tl.float32)
        kbase = (t[:, None].to(tl.int64) * HK + kh) * 128
        tl.store(K_OUT + kbase + col[None, :], o0.to(tl.bfloat16), valid[:, None])
        tl.store(K_OUT + kbase + 64 + col[None, :], o1.to(tl.bfloat16), valid[:, None])


@triton.jit
def _qkv_bwd_nvfp4(
    DQ,
    DK,
    DV,
    JOINED,
    WQ,
    WK,
    COS,
    SIN,
    RSTD_Q,
    RSTD_K,
    RQ,
    RS,
    CQ,
    CS,
    DW_Q,
    DW_K,
    T: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    HV: tl.constexpr,
):
    tb = tl.program_id(0)
    num_tb = tl.num_programs(0)
    h = tl.program_id(1)
    col = tl.arange(0, 64)
    total_h: tl.constexpr = HQ + HK + HV
    c0 = h * 128 + col
    c1 = h * 128 + 64 + col
    if h >= HQ + HK:
        vh = h - HQ - HK
        for start in range(tb * 32, T, num_tb * 32):
            t = start + tl.arange(0, 32)
            vbase = (t[:, None].to(tl.int64) * HV + vh) * 128
            v0 = tl.load(DV + vbase + col[None, :]).to(tl.float32) * 65536.0
            v1 = tl.load(DV + vbase + 64 + col[None, :]).to(tl.float32) * 65536.0
            nvfp4.pack_tile(v0, RQ, RS, t, c0, total_h * 128, 32, 64, True)
            nvfp4.pack_tile(tl.trans(v0), CQ, CS, c0, t, T, 64, 32, True)
            nvfp4.pack_tile(v1, RQ, RS, t, c1, total_h * 128, 32, 64, True)
            nvfp4.pack_tile(tl.trans(v1), CQ, CS, c1, t, T, 64, 32, True)
        return
    dw0 = tl.zeros((64,), dtype=tl.float32)
    dw1 = tl.zeros((64,), dtype=tl.float32)
    if h < HQ:
        w0 = tl.load(WQ + col).to(tl.float32)
        w1 = tl.load(WQ + 64 + col).to(tl.float32)
        for start in range(tb * 32, T, num_tb * 32):
            t = start + tl.arange(0, 32)
            qbase = (t[:, None].to(tl.int64) * HQ + h) * 128
            cs_base = t[:, None].to(tl.int64) * 128
            jbase = t[:, None].to(tl.int64) * (total_h * 128) + h * 128
            d0 = tl.load(DQ + qbase + col[None, :]).to(tl.float32)
            d1 = tl.load(DQ + qbase + 64 + col[None, :]).to(tl.float32)
            c1s = tl.load(COS + cs_base + col[None, :]).to(tl.float32)
            s1s = tl.load(SIN + cs_base + col[None, :]).to(tl.float32)
            c2s = tl.load(COS + cs_base + 64 + col[None, :]).to(tl.float32)
            s2s = tl.load(SIN + cs_base + 64 + col[None, :]).to(tl.float32)
            dy0 = ((d0 * c1s).to(tl.bfloat16).to(tl.float32) + (d1 * s2s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            dy1 = ((d1 * c2s).to(tl.bfloat16).to(tl.float32) - (d0 * s1s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            x0 = tl.load(JOINED + jbase + col[None, :]).to(tl.float32)
            x1 = tl.load(JOINED + jbase + 64 + col[None, :]).to(tl.float32)
            inv = tl.load(RSTD_Q + t.to(tl.int64) * HQ + h)
            m0 = dy0.to(tl.float32) * w0[None, :]
            m1 = dy1.to(tl.float32) * w1[None, :]
            coeff = -(1.0 / 128.0) * inv * inv * tl.sum(m0 * x0 + m1 * x1, 1)
            dx0 = (inv[:, None] * (m0 + coeff[:, None] * x0)).to(tl.bfloat16).to(tl.float32) * 65536.0
            dx1 = (inv[:, None] * (m1 + coeff[:, None] * x1)).to(tl.bfloat16).to(tl.float32) * 65536.0
            nvfp4.pack_tile(dx0, RQ, RS, t, c0, total_h * 128, 32, 64, True)
            nvfp4.pack_tile(tl.trans(dx0), CQ, CS, c0, t, T, 64, 32, True)
            nvfp4.pack_tile(dx1, RQ, RS, t, c1, total_h * 128, 32, 64, True)
            nvfp4.pack_tile(tl.trans(dx1), CQ, CS, c1, t, T, 64, 32, True)
            dw0 += tl.sum((dy0 * (x0 * inv[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
            dw1 += tl.sum((dy1 * (x1 * inv[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
        dw_off = (tb * HQ + h) * 128
        tl.store(DW_Q + dw_off + col, dw0)
        tl.store(DW_Q + dw_off + 64 + col, dw1)
    else:
        kh = h - HQ
        w0 = tl.load(WK + col).to(tl.float32)
        w1 = tl.load(WK + 64 + col).to(tl.float32)
        for start in range(tb * 32, T, num_tb * 32):
            t = start + tl.arange(0, 32)
            kbase = (t[:, None].to(tl.int64) * HK + kh) * 128
            cs_base = t[:, None].to(tl.int64) * 128
            jbase = t[:, None].to(tl.int64) * (total_h * 128) + h * 128
            d0 = tl.load(DK + kbase + col[None, :]).to(tl.float32)
            d1 = tl.load(DK + kbase + 64 + col[None, :]).to(tl.float32)
            c1s = tl.load(COS + cs_base + col[None, :]).to(tl.float32)
            s1s = tl.load(SIN + cs_base + col[None, :]).to(tl.float32)
            c2s = tl.load(COS + cs_base + 64 + col[None, :]).to(tl.float32)
            s2s = tl.load(SIN + cs_base + 64 + col[None, :]).to(tl.float32)
            dy0 = ((d0 * c1s).to(tl.bfloat16).to(tl.float32) + (d1 * s2s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            dy1 = ((d1 * c2s).to(tl.bfloat16).to(tl.float32) - (d0 * s1s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
            x0 = tl.load(JOINED + jbase + col[None, :]).to(tl.float32)
            x1 = tl.load(JOINED + jbase + 64 + col[None, :]).to(tl.float32)
            inv = tl.load(RSTD_K + t.to(tl.int64) * HK + kh)
            m0 = dy0.to(tl.float32) * w0[None, :]
            m1 = dy1.to(tl.float32) * w1[None, :]
            coeff = -(1.0 / 128.0) * inv * inv * tl.sum(m0 * x0 + m1 * x1, 1)
            dx0 = (inv[:, None] * (m0 + coeff[:, None] * x0)).to(tl.bfloat16).to(tl.float32) * 65536.0
            dx1 = (inv[:, None] * (m1 + coeff[:, None] * x1)).to(tl.bfloat16).to(tl.float32) * 65536.0
            nvfp4.pack_tile(dx0, RQ, RS, t, c0, total_h * 128, 32, 64, True)
            nvfp4.pack_tile(tl.trans(dx0), CQ, CS, c0, t, T, 64, 32, True)
            nvfp4.pack_tile(dx1, RQ, RS, t, c1, total_h * 128, 32, 64, True)
            nvfp4.pack_tile(tl.trans(dx1), CQ, CS, c1, t, T, 64, 32, True)
            dw0 += tl.sum((dy0 * (x0 * inv[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
            dw1 += tl.sum((dy1 * (x1 * inv[:, None]).to(tl.bfloat16)).to(tl.float32), 0)
        dw_off = (tb * HK + kh) * 128
        tl.store(DW_K + dw_off + col, dw0)
        tl.store(DW_K + dw_off + 64 + col, dw1)


class _FusedQKVProjNormRopeGate(torch.autograd.Function):
    """Fused QKV+Gate BF16 forward, Q/K norm+RoPE, and direct NVFP4 backward without a BF16 d_joined buffer."""

    @staticmethod
    def forward(ctx, x, wq, wk, wv, wg, wq_norm, wk_norm, cos, sin, hq, hk, hv, eps_q, eps_k, upcast):
        tokens = x.size(1)
        flat = x.reshape(tokens, x.size(-1)).contiguous()
        w = torch.cat((wq, wk, wv))
        xc, sx = nvfp4.pack_transposed(flat)
        joined = F.linear(flat, w)
        gate = F.linear(flat, wg).reshape(*x.shape[:-1], wg.size(0))
        cos_c = cos.reshape(tokens, 128).contiguous()
        sin_c = sin.reshape(tokens, 128).contiguous()
        q_out = joined.new_empty((tokens, hq, 128))
        k_out = joined.new_empty((tokens, hk, 128))
        v_out = joined.new_empty((tokens, hv, 128))
        rstd_q = joined.new_empty((tokens, hq), dtype=torch.float32)
        rstd_k = joined.new_empty((tokens, hk), dtype=torch.float32)
        _qkv_norm_rope_fwd[(triton.cdiv(tokens, 16), hq + hk + hv)](
            joined, wq_norm, wk_norm, cos_c, sin_c, q_out, k_out, v_out, rstd_q, rstd_k,
            tokens, hq, hk, hv, eps_q, eps_k, 16, upcast, num_warps=4, enable_fp_fusion=False,
        )
        ctx.save_for_backward(wq, wk, wv, wg, wq_norm, wk_norm, flat, xc, sx, joined, cos_c, sin_c, rstd_q, rstd_k)
        ctx.meta = (x.shape, hq, hk, hv)
        return q_out, k_out, v_out, gate

    @staticmethod
    @once_differentiable
    def backward(ctx, dq, dk, dv, grad_gate):
        wq, wk, wv, wg, wq_norm, wk_norm, flat, xc, sx, joined, cos_c, sin_c, rstd_q, rstd_k = ctx.saved_tensors
        input_shape, hq, hk, hv = ctx.meta
        tokens = flat.size(0)
        qkv_dim = (hq + hk + hv) * 128
        num_tb = min(tokens // 32, 64)
        rq, rs = nvfp4.buffers(joined, tokens, qkv_dim)
        cq, cs = nvfp4.buffers(joined, qkv_dim, tokens)
        partial_dwq = wq_norm.new_empty((num_tb, hq, 128), dtype=torch.float32)
        partial_dwk = wk_norm.new_empty((num_tb, hk, 128), dtype=torch.float32)
        _qkv_bwd_nvfp4[(num_tb, hq + hk + hv)](
            dq.contiguous(), dk.contiguous(), dv.contiguous(), joined, wq_norm, wk_norm, cos_c, sin_c,
            rstd_q, rstd_k, rq, rs, cq, cs, partial_dwq, partial_dwk,
            tokens, hq, hk, hv, num_warps=4, enable_fp_fusion=False,
        )
        dwq_norm = partial_dwq.sum(dim=(0, 1)).to(wq_norm.dtype)
        dwk_norm = partial_dwk.sum(dim=(0, 1)).to(wk_norm.dtype)
        w = torch.cat((wq, wk, wv))
        one, inv_65536, inv_64 = nvfp4.backward_scales(flat.device)
        dx = nvfp4.scaled_product((rq, rs), nvfp4.pack_transposed(w, 64.0), inv_65536, inv_64)
        dw = nvfp4.scaled_product((cq, cs), (xc, sx), inv_65536, one)
        dg_flat = grad_gate.reshape(-1, grad_gate.size(-1))
        dx.addmm_(dg_flat, wg)
        dwg = dg_flat.T @ flat
        dq_w, dk_w, dv_w = dw.split((wq.size(0), wk.size(0), wv.size(0)), dim=0)
        return (
            dx.reshape(input_shape), dq_w.contiguous(), dk_w.contiguous(), dv_w.contiguous(), dwg,
            dwq_norm, dwk_norm, None, None, None, None, None, None, None, None,
        )


@triton.jit
def _head_gate_fwd(X, G, Y, T, HEADS: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    valid = t < T
    g = tl.load(G + t * HEADS + h, valid, other=0.0).to(tl.float32)
    s = tl.sigmoid(g).to(tl.bfloat16).to(tl.float32)
    ix = (t[:, None] * HEADS + h) * D + d[None, :]
    x = tl.load(X + ix, valid[:, None], other=0.0).to(tl.float32)
    tl.store(Y + ix, (x * s[:, None]).to(tl.bfloat16), valid[:, None])


@triton.jit
def _head_gate_bwd(X, G, DY, DX, DG, T, HEADS: tl.constexpr, D: tl.constexpr, BT: tl.constexpr):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    valid = t < T
    g = tl.load(G + t * HEADS + h, valid, other=0.0).to(tl.float32)
    s_f32 = tl.sigmoid(g)
    s_bf = s_f32.to(tl.bfloat16).to(tl.float32)
    ix = (t[:, None] * HEADS + h) * D + d[None, :]
    x = tl.load(X + ix, valid[:, None], other=0.0).to(tl.float32)
    dy = tl.load(DY + ix, valid[:, None], other=0.0).to(tl.float32)
    tl.store(DX + ix, (dy * s_bf[:, None]).to(tl.bfloat16), valid[:, None])
    dot = tl.sum(dy * x, 1)
    dg = dot * s_f32 * (1.0 - s_f32)
    tl.store(DG + t * HEADS + h, dg.to(tl.bfloat16), valid)


class _FusedHeadGate(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, gate):
        tokens, heads, head_dim = x.shape
        out = torch.empty((1, tokens, heads * head_dim), device=x.device, dtype=x.dtype)
        gate_flat = gate.reshape(tokens, heads).contiguous()
        x_contig = x.contiguous()
        _head_gate_fwd[(triton.cdiv(tokens, 16), heads)](x_contig, gate_flat, out, tokens, heads, head_dim, 16, num_warps=4)
        ctx.save_for_backward(x_contig, gate_flat)
        ctx.gate_shape = gate.shape
        return out

    @staticmethod
    @once_differentiable
    def backward(ctx, dy):
        x, gate = ctx.saved_tensors
        tokens, heads, head_dim = x.shape
        dx = torch.empty_like(x)
        dg = torch.empty_like(gate)
        _head_gate_bwd[(triton.cdiv(tokens, 16), heads)](
            x, gate, dy.contiguous(), dx, dg, tokens, heads, head_dim, 16, num_warps=4
        )
        return dx, dg.reshape(ctx.gate_shape)


def _project(attention, x, cos, sin, upcast):
    hq = attention.q_proj.out_features // attention.head_dim
    hk = attention.k_proj.out_features // attention.head_dim
    hv = attention.v_proj.out_features // attention.head_dim
    return _FusedQKVProjNormRopeGate.apply(
        x,
        attention.q_proj.weight,
        attention.k_proj.weight,
        attention.v_proj.weight,
        attention.gate_proj.weight,
        attention.q_norm.weight,
        attention.k_norm.weight,
        cos,
        sin,
        hq,
        hk,
        hv,
        attention.q_norm.variance_epsilon,
        attention.k_norm.variance_epsilon,
        upcast,
    )


def _attention_forward(
    attention,
    original,
    tokens,
    deterministic,
    hidden_states,
    position_embeddings,
    attention_mask,
    past_key_values=None,
    varlen=None,
    **kwargs,
):
    if not attention.training or not torch.is_grad_enabled() or past_key_values is not None:
        return original(hidden_states, position_embeddings, attention_mask, past_key_values, **kwargs)
    if hidden_states.shape != (1, tokens, attention.q_proj.in_features) or hidden_states.dtype != torch.bfloat16:
        raise ValueError("Joined LFM3 attention requires its warmed BF16 pack shape")
    release = sys.modules[type(attention).__module__]
    upcast = getattr(release.apply_rotary_pos_emb, "_halo_rotary_upcast", True)
    q, k, v, gate = _project(attention, hidden_states, *position_embeddings, upcast)
    if varlen is not None:
        from flash_attn import flash_attn_varlen_func  # noqa: PLC0415

        cu_seqlens, max_seqlen = varlen
        window_size = (attention.sliding_window - 1, 0) if attention.sliding_window is not None else (-1, -1)
        output = flash_attn_varlen_func(
            q,
            k,
            v,
            cu_seqlens,
            cu_seqlens,
            max_seqlen,
            max_seqlen,
            dropout_p=0.0,
            softmax_scale=attention.scaling,
            causal=True,
            window_size=window_size,
            deterministic=deterministic,
        )
        scores = None
    else:
        backend = release.ALL_ATTENTION_FUNCTIONS.get_interface(
            attention.config._attn_implementation, release.eager_attention_forward
        )
        output, scores = backend(
            attention,
            q.unsqueeze(0).transpose(1, 2),
            k.unsqueeze(0).transpose(1, 2),
            v.unsqueeze(0).transpose(1, 2),
            attention_mask,
            dropout=0.0,
            scaling=attention.scaling,
            sliding_window=attention.sliding_window,
            **kwargs,
        )
        output = output[0]
    gated = _FusedHeadGate.apply(output, gate)
    return nvfp4.nvfp4_linear(gated, attention.o_proj.weight), scores


def _model_forward(
    model,
    original,
    tokens,
    input_ids=None,
    attention_mask=None,
    position_ids=None,
    past_key_values=None,
    inputs_embeds=None,
    use_cache=None,
    **kwargs,
):
    if (
        not model.training
        or not torch.is_grad_enabled()
        or past_key_values is not None
        or use_cache
        or position_ids is None
        or position_ids.shape != (1, tokens)
        or kwargs.get("output_attentions")
        or kwargs.get("output_hidden_states")
    ):
        return original(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
    pending_queue = getattr(model, "_halo_lfm3_pending_varlen", None)
    pending = pending_queue.popleft() if pending_queue else None
    if pending is not None and pending[0] == tokens:
        _, cu_cpu, max_seqlen, seq_idx_cpu, mask_all_ones = pending
        if attention_mask is not None and mask_all_ones:
            attention_mask = None
    else:
        cu_cpu = max_seqlen = seq_idx_cpu = None
        if isinstance(attention_mask, torch.Tensor) and attention_mask.ndim == 2 and bool(attention_mask.all()):
            attention_mask = None
    if attention_mask is not None:
        return original(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
    if inputs_embeds is None:
        inputs_embeds = model.embed_tokens(input_ids)
    if cu_cpu is not None:
        device = position_ids.device
        cu_seqlens = cu_cpu.to(device=device, non_blocking=True)
        seq_idx = seq_idx_cpu.to(device=device, non_blocking=True) if seq_idx_cpu is not None else None
    else:
        restarts = torch.diff(position_ids, prepend=position_ids[:, :1] - 1, dim=-1) != 1
        starts = torch.nonzero(restarts[0], as_tuple=False).flatten().to(torch.int32)
        cu_seqlens = torch.cat((starts.new_zeros(1), starts, starts.new_tensor([tokens])))
        max_seqlen = int((cu_seqlens[1:] - cu_seqlens[:-1]).max().item())
        seq_idx = restarts.cumsum(-1).to(torch.int32) if starts.numel() > 0 else None
    varlen = (cu_seqlens, max_seqlen)
    position_embeddings = {
        layer_type: model.rotary_emb(inputs_embeds, position_ids=position_ids, layer_type=layer_type)
        for layer_type in model.rotary_emb.layer_types
    }
    defer_residual = getattr(model, "_halo_lfm3_residual_norm", False)
    hidden_states = inputs_embeds
    for i, decoder_layer in enumerate(model.layers[: model.config.num_hidden_layers]):
        layer_type = model.config.layer_types[i]
        hidden_states = decoder_layer(
            hidden_states,
            attention_mask=None,
            position_embeddings=position_embeddings.get(layer_type),
            position_ids=position_ids,
            past_key_values=None,
            seq_idx=seq_idx,
            varlen=varlen,
            defer_residual=defer_residual,
        )
    if isinstance(hidden_states, tuple):
        if len(hidden_states) == 3:
            hidden_states = sandwich_final_norm(
                hidden_states[1], hidden_states[0], hidden_states[2], model.embedding_norm
            )
        else:
            hidden_states = add_final_norm(hidden_states[1], hidden_states[0], model.embedding_norm)
    else:
        hidden_states = model.embedding_norm(hidden_states)
    return BaseModelOutputWithPast(last_hidden_state=hidden_states, past_key_values=None)


def install_joined_attention(model, tokens, *, deterministic=False):
    """Install FP8 attention projections, fused QKV norm+RoPE, fused head gating and varlen FA2."""
    from flash_attn import flash_attn_varlen_func  # noqa: PLC0415

    if tokens <= 0 or tokens % 128:
        raise ValueError("Joined LFM3 attention requires a packed token count divisible by 128")
    warmed = set()
    for layer in model.model.layers:
        if not layer.is_attention_layer:
            continue
        module: nn.Module = layer.self_attn
        projections = (module.q_proj, module.k_proj, module.v_proj, module.gate_proj, module.o_proj)
        qkv_out = module.q_proj.out_features + module.k_proj.out_features + module.v_proj.out_features
        if (
            module.head_dim != 128
            or qkv_out % 128
            or module.q_proj.in_features % 128
            or module.o_proj.out_features % 128
            or any(
                type(p) is not nn.Linear
                or p.bias is not None
                or not p.weight.requires_grad
                or not p.weight.is_cuda
                or p.weight.dtype != torch.bfloat16
                for p in projections
            )
            or any(
                n.weight.shape != (128,)
                or n.weight.dtype != torch.bfloat16
                or not n.weight.is_cuda
                or not n.weight.requires_grad
                for n in (module.q_norm, module.k_norm)
            )
        ):
            raise ValueError(
                "Joined LFM3 attention requires trainable bias-free aligned CUDA BF16 projections and width-128 heads"
            )
        weights = tuple(p.weight for p in projections)
        release = sys.modules[type(module).__module__]
        upcast = getattr(release.apply_rotary_pos_emb, "_halo_rotary_upcast", True)
        key = (weights[0].device, *(w.shape for w in weights), module.sliding_window, upcast)
        if key not in warmed:
            with torch.inference_mode(False), torch.enable_grad(), torch.cuda.device(weights[0].device):
                x = weights[0].new_zeros((1, tokens, weights[0].size(1)), requires_grad=True)
                cos = weights[0].new_ones((1, tokens, module.head_dim))
                sin = torch.zeros_like(cos)
                q, k, v, gate = _project(module, x, cos, sin, upcast)
                cu = torch.tensor([0, tokens], dtype=torch.int32, device=x.device)
                win = (module.sliding_window - 1, 0) if module.sliding_window is not None else (-1, -1)
                attn_out = flash_attn_varlen_func(
                    q, k, v, cu, cu, tokens, tokens,
                    dropout_p=0.0, softmax_scale=module.scaling, causal=True, window_size=win,
                    deterministic=deterministic,
                )
                out = nvfp4.nvfp4_linear(_FusedHeadGate.apply(attn_out, gate), module.o_proj.weight)
                torch.autograd.grad(
                    out,
                    (x, *weights, module.q_norm.weight, module.k_norm.weight),
                    torch.zeros_like(out),
                )
            warmed.add(key)
        module.forward = partial(_attention_forward, module, module.forward, tokens, deterministic)
    if not warmed:
        raise ValueError("Joined LFM3 attention requires at least one attention layer")
    backbone = model.model
    backbone.forward = partial(_model_forward, backbone, backbone.forward, tokens)
