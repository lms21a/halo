"""LFM3 inference: width-7 gated convolution, FP32 RoPE, and head gates."""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from halo.inference.lfm3.compressed_kv import pack_int4, to_e4m3


@triton.jit
def _conv(
    BCX,
    W,
    STATE,
    Y,
    ACTIVE,
    SLOTS,
    H: tl.constexpr,
    K: tl.constexpr,
    MASKED: tl.constexpr,
    INDEXED: tl.constexpr,
    BLOCK: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
    SCALES=None,
):
    row = tl.program_id(0)
    slot = tl.load(SLOTS + row) if INDEXED else row
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    b = tl.load(BCX + row * 3 * H + d, d < H, 0).to(tl.float32)
    c = tl.load(BCX + row * 3 * H + H + d, d < H, 0).to(tl.float32)
    x = tl.load(BCX + row * 3 * H + 2 * H + d, d < H, 0).to(tl.float32)
    bx = (b * x).to(BCX.dtype.element_ty).to(tl.float32)
    acc = tl.full((BLOCK,), 0, tl.float32)
    enabled = tl.load(ACTIVE + row) if MASKED else True
    # Padding has no physical state. Reading slot zero here would race a live update.
    valid = (d < H) & (slot >= 0) if INDEXED else d < H
    state = STATE + slot * H * K + d * SH
    for k in tl.static_range(K - 1):
        old = tl.load(state + (k + 1) * SK, valid, 0)
        w = tl.load(W + d * K + k, d < H, 0).to(tl.float32)
        acc += old.to(tl.float32) * w
        tl.store(state + k * SK, old, valid & enabled)
    w = tl.load(W + d * K + K - 1, d < H, 0).to(tl.float32)
    acc += bx * w
    tl.store(state + (K - 1) * SK, bx, valid & enabled)
    value = acc.to(BCX.dtype.element_ty).to(tl.float32) * c
    if SCALES is not None:
        value = value.to(BCX.dtype.element_ty).to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(value), 0) / 448.0, 1.0e-12)
        tl.store(SCALES + row, scale)
        value = tl.clamp(value / scale, -448.0, 448.0)
    tl.store(Y + row * H + d, value, d < H)


def conv_update(bcx, weight, state, active=None, slot_ids=None, *, quantize=False):
    h, k = weight.shape
    rows = bcx.size(0)
    out = torch.empty((rows, h), device=bcx.device, dtype=torch.float8_e4m3fn if quantize else bcx.dtype)
    scales = torch.empty(rows, device=bcx.device, dtype=torch.float32) if quantize else None
    block = triton.next_power_of_2(h) if quantize else 256
    _conv[(rows, triton.cdiv(h, block))](
        bcx,
        weight,
        state,
        out,
        active,
        slot_ids,
        h,
        k,
        active is not None,
        slot_ids is not None,
        block,
        state.stride(1),
        state.stride(2),
        scales,
        num_warps=16 if quantize and rows < 512 else 4,
        enable_fp_fusion=False,
    )
    return (out, scales) if quantize else out


@triton.jit
def _qkv(
    X,
    QW,
    KW,
    COS,
    SIN,
    POS,
    Q,
    K,
    V,
    QH: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    EPS: tl.constexpr,
    KS=None,
    VS=None,
    ACTIVE=None,
    SLOTS=None,
    CAP: tl.constexpr = 0,
    C0: tl.constexpr = 0,
    C1: tl.constexpr = 0,
    C2: tl.constexpr = 0,
    RING: tl.constexpr = False,
    PREFIX_LENGTHS=None,
    REPEATS: tl.constexpr = 1,
    PROMPT: tl.constexpr = 0,
    TAIL: tl.constexpr = 0,
    INT4: tl.constexpr = False,
):
    row, head = tl.program_id(0), tl.program_id(1)
    d = tl.arange(0, D)
    value = tl.load(X + row * WIDTH + head * D + d).to(tl.float32)
    w = tl.load(QW + d).to(tl.float32) if head < QH else tl.load(KW + d).to(tl.float32)
    norm = (value * tl.rsqrt(tl.sum(value * value, 0) / D + EPS)).to(X.dtype.element_ty).to(tl.float32)
    norm = (norm * w).to(X.dtype.element_ty).to(tl.float32)
    other = tl.gather(norm, (d + D // 2) % D, axis=0)
    pos = tl.load(POS + row)
    cos = tl.load(COS + pos * (D // 2) + d % (D // 2)).to(X.dtype.element_ty).to(tl.float32)
    sin = tl.load(SIN + pos * (D // 2) + d % (D // 2)).to(X.dtype.element_ty).to(tl.float32)
    # LFM3 does both products and the sum in FP32 (unlike LFM2).
    rotated = norm * cos + tl.where(d < D // 2, -other, other) * sin
    if head < QH:
        tl.store(Q + (row * QH + head) * D + d, rotated)
    else:
        kh = head - QH
        v = tl.load(X + row * WIDTH + (QH + KH + kh) * D + d)
        if CAP:
            enabled = tl.load(ACTIVE + row) if ACTIVE is not None else True
            if enabled:
                slot = tl.load(SLOTS + row) if SLOTS is not None else row
                physical = pos % CAP if RING else pos
                writable = True
                if REPEATS > 1:
                    group = slot // REPEATS
                    prefix = tl.load(PREFIX_LENGTHS + group)
                    writable = pos >= prefix
                    physical = PROMPT + (slot % REPEATS) * TAIL + pos - prefix
                    slot = group
                offset = slot.to(tl.int64) * C0 + physical * C1 + kh * C2
                k = rotated.to(X.dtype.element_ty).to(tl.float32)
                v32 = v.to(tl.float32)
                limit: tl.constexpr = 7.0 if INT4 else 448.0
                ks = tl.maximum(tl.max(tl.abs(k), 0) / limit, 1.0e-12)
                vs = tl.maximum(tl.max(tl.abs(v32), 0) / limit, 1.0e-12)
                if INT4:
                    byte = tl.arange(0, D // 2)
                    k4 = pack_int4(tl.reshape(k, (1, D)), ks, 1, D)
                    v4 = pack_int4(tl.reshape(v32, (1, D)), vs, 1, D)
                    tl.store(K + offset + byte, tl.reshape(k4, (D // 2,)), writable)
                    tl.store(V + offset + byte, tl.reshape(v4, (D // 2,)), writable)
                else:
                    tl.store(K + offset + d, to_e4m3(k / ks), writable)
                    tl.store(V + offset + d, to_e4m3(v32 / vs), writable)
                stored_dim: tl.constexpr = D // 2 if INT4 else D
                tl.store(KS + offset // stored_dim, ks, writable)
                tl.store(VS + offset // stored_dim, vs, writable)
        else:
            tl.store(K + (row * KH + kh) * D + d, rotated)
            tl.store(V + (row * KH + kh) * D + d, v)


def prepare_qkv(x, qw, kw, cos, sin, positions, qh, kh, dim, eps):
    q = torch.empty((x.size(0), 1, qh, dim), device=x.device, dtype=x.dtype)
    k = torch.empty((x.size(0), 1, kh, dim), device=x.device, dtype=x.dtype)
    v = torch.empty_like(k)
    _qkv[(x.size(0), qh + kh)](
        x, qw, kw, cos, sin, positions, q, k, v, qh, kh, dim, x.size(1), eps, num_warps=4, enable_fp_fusion=False
    )
    return q, k, v


def prepare_q_and_store_kv(
    x, qw, kw, cos, sin, positions, qh, kh, dim, eps, storage, active, slots, ring, shared_prompt=None
):
    kc, vc, ks, vs = storage
    q = torch.empty((x.size(0), 1, qh, dim), device=x.device, dtype=x.dtype)
    lengths, repeats, prompt = shared_prompt or (None, 1, 0)
    tail = (kc.size(1) - prompt) // repeats if shared_prompt else 0
    _qkv[(x.size(0), qh + kh)](
        x,
        qw,
        kw,
        cos,
        sin,
        positions,
        q,
        kc,
        vc,
        qh,
        kh,
        dim,
        x.size(1),
        eps,
        ks,
        vs,
        active,
        slots,
        kc.size(1),
        *kc.stride()[:3],
        ring,
        lengths,
        repeats,
        prompt,
        tail,
        kc.dtype == torch.uint8,
        num_warps=4,
        enable_fp_fusion=False,
    )
    return q


@triton.jit
def _gate(
    X,
    PACKED,
    Y,
    SCALES,
    H: tl.constexpr,
    D: tl.constexpr,
    WIDTH: tl.constexpr,
    OFFSET: tl.constexpr,
    BLOCK: tl.constexpr,
    QUANTIZE: tl.constexpr,
):
    row = tl.program_id(0)
    col = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(X + row * H * D + col, col < H * D, 0).to(tl.float32)
    gate = tl.load(PACKED + row * WIDTH + OFFSET + col // D, col < H * D, 0).to(tl.float32)
    gate = (1.0 / (1.0 + tl.exp(-gate))).to(X.dtype.element_ty).to(tl.float32)
    out = (value * gate).to(X.dtype.element_ty)
    if QUANTIZE:
        # One CTA owns the whole row and writes the next projection's input.
        rounded = out.to(tl.float32)
        scale = tl.maximum(tl.max(tl.abs(rounded), 0) / 448.0, 1.0e-12)
        tl.store(SCALES + row, scale)
        tl.store(Y + row * H * D + col, tl.minimum(tl.maximum(rounded / scale, -448.0), 448.0), col < H * D)
    else:
        tl.store(Y + row * H * D + col, out, col < H * D)


def head_gate(attended, packed, heads, dim, *, quantize=False):
    rows, width = attended.size(0), heads * dim
    dtype = torch.float8_e4m3fn if quantize else attended.dtype
    out = torch.empty((rows, width), device=attended.device, dtype=dtype)
    scales = torch.empty(rows, device=attended.device, dtype=torch.float32) if quantize else None
    block = triton.next_power_of_2(width) if quantize else 256
    _gate[(rows, triton.cdiv(width, block))](
        attended, packed, out, scales, heads, dim, packed.size(1), packed.size(1) - heads, block, quantize
    )
    return (out, scales) if quantize else out


@triton.jit
def _sandwich(X, POST, RES, PRE, Y, SUM, H: tl.constexpr, EPS: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    d = tl.arange(0, BLOCK)
    x = tl.load(X + row * H + d, d < H, 0).to(tl.float32)
    post = tl.load(POST + d, d < H, 0).to(tl.float32)
    x = (x * tl.rsqrt(tl.sum(x * x, 0) / H + EPS)).to(X.dtype.element_ty).to(tl.float32)
    x = (x * post).to(X.dtype.element_ty).to(tl.float32)
    r = tl.load(RES + row * H + d, d < H, 0).to(tl.float32)
    x = (x + r).to(X.dtype.element_ty).to(tl.float32)
    tl.store(SUM + row * H + d, x, d < H)
    pre = tl.load(PRE + d, d < H, 0).to(tl.float32)
    norm = (x * tl.rsqrt(tl.sum(x * x, 0) / H + EPS)).to(X.dtype.element_ty).to(tl.float32)
    tl.store(Y + row * H + d, norm * pre, d < H)


def sandwich_norm(x, post_weight, residual, pre_weight, eps):
    out, summed = torch.empty_like(x), torch.empty_like(x)
    _sandwich[(x.size(0),)](
        x,
        post_weight,
        residual,
        pre_weight,
        out,
        summed,
        x.size(1),
        eps,
        triton.next_power_of_2(x.size(1)),
        enable_fp_fusion=False,
    )
    return out, summed
