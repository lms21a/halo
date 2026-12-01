"""Fused long-prompt operations for the native LFM3 FP8 path."""

import torch
import triton
import triton.language as tl


@triton.jit
def _eager_sumsq(x, WIDTH: tl.constexpr):
    # PyTorch's contiguous FP32 mean assigns four adjacent values to each
    # lane, accumulating successive 128-element stripes before the warp sum.
    i = tl.arange(0, 128)
    sums = tl.full((128,), 0, tl.float32)
    for stripe in tl.static_range(WIDTH // 128):
        value = tl.gather(x, stripe * 128 + i, 0)
        sums += value * value
    lanes = 4 * tl.arange(0, 32)
    total = tl.gather(sums, lanes, 0) + tl.gather(sums, lanes + 1, 0)
    total += tl.gather(sums, lanes + 2, 0)
    total += tl.gather(sums, lanes + 3, 0)
    return tl.sum(total, 0)


@triton.jit
def _norm(X, W, R, Y, WIDTH: tl.constexpr, EPS: tl.constexpr, ADD: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    d = tl.arange(0, WIDTH)
    value = tl.load(X + row * WIDTH + d).to(tl.float32)
    inv = tl.rsqrt(_eager_sumsq(value, WIDTH) / WIDTH + EPS)
    dtype: tl.constexpr = X.dtype.element_ty
    normalized = (value * inv).to(dtype).to(tl.float32)
    out = (normalized * tl.load(W + d).to(tl.float32)).to(dtype)
    if ADD:
        out = out.to(tl.float32) + tl.load(R + row * WIDTH + d).to(tl.float32)
    tl.store(Y + row * WIDTH + d, out)


def prefill_norm(x, weight, eps, residual=None):
    out = torch.empty_like(x)
    _norm[(x.numel() // x.size(-1),)](
        x, weight, residual, out, x.size(-1), eps, residual is not None, num_warps=1, enable_fp_fusion=False
    )
    return out


@triton.jit(do_not_specialize=["seq_len"])
def _conv(
    BCX,
    W,
    LENGTHS,
    STATE,
    OUT,
    seq_len,
    H: tl.constexpr,
    K: tl.constexpr,
    BT: tl.constexpr,
    BH: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
):
    channel = tl.program_id(0) * BH + tl.arange(0, BH)
    block = tl.program_id(1)
    batch = tl.program_id(2).to(tl.int64)
    t = block * BT + tl.arange(0, BT)
    base = BCX + batch * seq_len * 3 * H
    acc = tl.full((BT, BH), 0, tl.float32)
    for tap in tl.static_range(K):
        src = t - (K - 1) + tap
        offsets = src[:, None] * (3 * H) + channel[None, :]
        valid = (src[:, None] >= 0) & (src[:, None] < seq_len) & (channel[None, :] < H)
        b = tl.load(base + offsets, valid, 0).to(tl.float32)
        x = tl.load(base + offsets + 2 * H, valid, 0).to(tl.float32)
        bx = (b * x).to(BCX.dtype.element_ty).to(tl.float32)
        w = tl.load(W + channel * K + tap, channel < H, 0).to(tl.float32)
        acc += bx * w[None, :]
    offsets = t[:, None] * (3 * H) + channel[None, :]
    valid = (t[:, None] < seq_len) & (channel[None, :] < H)
    gate = tl.load(base + offsets + H, valid, 0).to(tl.float32)
    tl.store(
        OUT + (batch * seq_len + t[:, None]) * H + channel[None, :],
        acc.to(BCX.dtype.element_ty).to(tl.float32) * gate,
        valid,
    )

    if block == 0:
        # Persist the last valid gated inputs, including left padding for
        # prompts shorter than the convolution kernel in a ragged batch.
        taps = tl.arange(0, triton.next_power_of_2(K))
        state_src = tl.load(LENGTHS + batch) - K + taps
        state_valid = (taps[:, None] < K) & (channel[None, :] < H)
        state_offsets = tl.maximum(state_src, 0)[:, None] * (3 * H) + channel[None, :]
        state_b = tl.load(base + state_offsets, state_valid, 0).to(tl.float32)
        state_x = tl.load(base + state_offsets + 2 * H, state_valid, 0).to(tl.float32)
        # The eager gather masks its clamped first token by multiplication,
        # preserving the sign of a padded zero in reused cache rows.
        state_bx = (state_b * state_x).to(BCX.dtype.element_ty).to(tl.float32)
        state_bx *= (state_src[:, None] >= 0).to(tl.float32)
        tl.store(STATE + batch * H * K + channel[None, :] * SH + taps[:, None] * SK, state_bx, state_valid)


def prefill_conv(packed, weight, lengths, state):
    batch, seq_len, _ = packed.shape
    hidden, taps = weight.shape
    out = torch.empty((batch, seq_len, hidden), device=packed.device, dtype=packed.dtype)
    _conv[(triton.cdiv(hidden, 64), triton.cdiv(seq_len, 16), batch)](
        packed,
        weight,
        lengths,
        state,
        out,
        seq_len,
        hidden,
        taps,
        16,
        64,
        state.stride(1),
        state.stride(2),
        num_warps=4,
        enable_fp_fusion=False,
    )
    return out


@triton.jit(do_not_specialize=["seq_len"])
def _qkv(
    X, QW, KW, COS, SIN, Q, K, V, seq_len, QH: tl.constexpr, KH: tl.constexpr, WIDTH: tl.constexpr, EPS: tl.constexpr
):
    row, head = tl.program_id(0).to(tl.int64), tl.program_id(1)
    d = tl.arange(0, 128)
    x = tl.load(X + row * WIDTH + head * 128 + d).to(tl.float32)
    weight = tl.load(QW + d) if head < QH else tl.load(KW + d)
    dtype: tl.constexpr = X.dtype.element_ty
    norm = (x * tl.rsqrt(_eager_sumsq(x, 128) / 128 + EPS)).to(dtype).to(tl.float32)
    norm = (norm * weight.to(tl.float32)).to(dtype).to(tl.float32)
    other = tl.gather(norm, (d + 64) % 128, 0)
    index = (tl.program_id(0) % seq_len) * 64 + d % 64
    cos = tl.load(COS + index).to(dtype).to(tl.float32)
    sin = tl.load(SIN + index).to(dtype).to(tl.float32)
    rotated = norm * cos + tl.where(d < 64, -other, other) * sin
    if head < QH:
        tl.store(Q + (row * QH + head) * 128 + d, rotated)
    else:
        kv_head = head - QH
        dst = (row * KH + kv_head) * 128 + d
        tl.store(K + dst, rotated)
        tl.store(V + dst, tl.load(X + row * WIDTH + (head + KH) * 128 + d))


def prefill_qkv(packed, attention, rope, query_heads, kv_heads, eps):
    b, s, width = packed.shape
    q = torch.empty((b, s, query_heads, 128), dtype=packed.dtype, device=packed.device)
    k = torch.empty((b, s, kv_heads, 128), dtype=packed.dtype, device=packed.device)
    v = torch.empty_like(k)
    _qkv[(b * s, query_heads + kv_heads)](
        packed,
        attention.q_norm_weight,
        attention.k_norm_weight,
        *rope,
        q,
        k,
        v,
        s,
        query_heads,
        kv_heads,
        width,
        eps,
        num_warps=1,
        enable_fp_fusion=False,
    )
    return q, k, v
