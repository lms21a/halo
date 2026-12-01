"""Causal multi-token appends to live LFM3 compressed KV and convolution slots."""

from __future__ import annotations

from itertools import accumulate

import torch
import triton
import triton.language as tl

from halo.inference.lfm3.compressed_kv import attend, decode_layout, store_kv


@triton.jit
def _copy_window(
    K,
    V,
    KS,
    VS,
    TK,
    TV,
    TKS,
    TVS,
    SLOTS,
    LENGTHS,
    OLD: tl.constexpr,
    NEW: tl.constexpr,
    SPAN: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
):
    row, offset, head = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    slot = tl.load(SLOTS + row)
    pos = tl.load(LENGTHS + slot) - SPAN + offset
    if pos >= 0:
        src = (slot * H + head) * OLD + pos % OLD
        dst = (row * H + head) * NEW + pos % NEW
        d = tl.arange(0, D)
        tl.store(TK + dst * D + d, tl.load(K + src * D + d))
        tl.store(TV + dst * D + d, tl.load(V + src * D + d))
        tl.store(TKS + dst, tl.load(KS + src))
        tl.store(TVS + dst, tl.load(VS + src))


@triton.jit
def _conv_chunk(
    BCX,
    W,
    STATE,
    Y,
    ROWS,
    OFFSETS,
    SLOTS,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
):
    token = tl.program_id(0)
    row = tl.load(ROWS + token)
    start = tl.load(OFFSETS + row)
    slot = tl.load(SLOTS + row)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    acc = tl.full((BLOCK,), 0, tl.float32)
    for tap in tl.static_range(K):
        source = token - K + 1 + tap
        b = tl.load(BCX + source * 3 * H + d, (source >= start) & (d < H), 0).to(tl.float32)
        x = tl.load(BCX + source * 3 * H + 2 * H + d, (source >= start) & (d < H), 0).to(tl.float32)
        old = tl.load(STATE + slot * H * K + d * SH + (K + source - start) * SK, (source < start) & (d < H), 0)
        bx = tl.where(source >= start, (b * x).to(BCX.dtype.element_ty), old)
        w = tl.load(W + d * K + tap, d < H, 0).to(tl.float32)
        acc += bx.to(tl.float32) * w
    gate = tl.load(BCX + token * 3 * H + H + d, d < H, 0).to(tl.float32)
    tl.store(Y + token * H + d, acc.to(BCX.dtype.element_ty).to(tl.float32) * gate, d < H)


@triton.jit
def _commit_conv(
    BCX,
    STATE,
    OFFSETS,
    SLOTS,
    H: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    BK: tl.constexpr,
    SH: tl.constexpr,
    SK: tl.constexpr,
):
    row = tl.program_id(0)
    start, end = tl.load(OFFSETS + row), tl.load(OFFSETS + row + 1)
    slot = tl.load(SLOTS + row)
    d = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    k = tl.arange(0, BK)
    src = end - K + k
    valid = (d[:, None] < H) & (k[None, :] < K)
    addr = src[None, :] * 3 * H + d[:, None]
    b = tl.load(BCX + addr, valid & (src[None, :] >= start), 0).to(tl.float32)
    x = tl.load(BCX + addr + 2 * H, valid & (src[None, :] >= start), 0).to(tl.float32)
    state = STATE + slot * H * K + d[:, None] * SH
    old = tl.load(state + (K + src[None, :] - start) * SK, valid & (src[None, :] < start), 0)
    tl.store(state + k[None, :] * SK, tl.where(src[None, :] >= start, (b * x).to(BCX.dtype.element_ty), old), valid)


class SuffixBatch:
    """Ragged forced inputs and optional single-token decode inputs in the same forward."""

    def __init__(self, cache, appends, decode_slots, inputs, final_slots, reference_batch):
        device = inputs.device
        slots = [slot for slot, _ in appends] + decode_slots
        lengths = [len(ids) for _, ids in appends] + [1] * len(decode_slots)
        offsets = [0, *accumulate(lengths)]
        self.slots = torch.tensor(slots, device=device, dtype=torch.long)
        self.offsets = torch.tensor(offsets, device=device, dtype=torch.int32)
        self.lengths = self.offsets[1:] - self.offsets[:-1]
        self.rows = torch.repeat_interleave(
            torch.arange(len(slots), device=device), self.lengths.long(), output_size=offsets[-1]
        )
        self.token_slots = self.slots[self.rows]
        local_positions = torch.arange(offsets[-1], device=device, dtype=torch.int32) - self.offsets[self.rows]
        self.positions = cache.seq_lens[self.token_slots] + local_positions
        forced = torch.tensor([token for _, ids in appends for token in ids], device=device, dtype=torch.long)
        self.tokens = torch.cat((forced, inputs[self.slots[len(appends) :]])) if decode_slots else forced
        self.reference_batch = reference_batch
        self.indexed_reference = reference_batch < cache.max_slots
        self.width = max(lengths)
        self.scratch = {}
        output_rows = [i for i, slot in enumerate(slots) if i >= len(appends) or slot in final_slots]
        output_rows = torch.tensor(output_rows, device=device, dtype=torch.long)
        self.output_slots = self.slots[output_rows]
        self.output_indices = (self.offsets[output_rows + 1] - 1).long()

    def attention(self, q, k, v, cache, layer, *, scale, ring):
        i = layer.cache_index
        kc, vc, ks, vs = cache.k_cache[i], cache.v_cache[i], cache.k_scales[i], cache.v_scales[i]
        _, _, heads, dim = k.shape
        config = decode_layout(self.reference_batch, heads, dim, self.indexed_reference, cache.max_seq_len)
        slots = self.token_slots
        if ring:
            # Stage the suffix and W-1 older positions in an extended ring.
            # This preserves keys needed by early queries even across a wrap.
            old = kc.size(1)
            stored_dim = kc.size(-1)
            span = min(old - 1, layer.window - 1)
            capacity = triton.next_power_of_2(span + self.width)
            if capacity not in self.scratch:
                shape = (self.slots.numel(), heads, capacity)

                def empty_cache(value):
                    return torch.empty(
                        (*shape, stored_dim) if value else shape,
                        device=k.device,
                        dtype=kc.dtype if value else ks.dtype,
                    ).transpose(1, 2)

                self.scratch[capacity] = (empty_cache(True), empty_cache(True), empty_cache(False), empty_cache(False))
            temp = self.scratch[capacity]
            if span:
                _copy_window[(self.slots.numel(), span, heads)](
                    kc, vc, ks, vs, *temp, self.slots, cache.seq_lens, old, capacity, span, heads, stored_dim
                )
            store_kv(k, v, *temp, positions=self.positions, slot_ids=self.rows, ring=True)
        store_kv(k, v, kc, vc, ks, vs, positions=self.positions, slot_ids=slots, ring=ring)
        if ring:
            kc, vc, ks, vs = temp
            slots = self.rows
        return attend(
            q,
            kc,
            vc,
            ks,
            vs,
            self.positions,
            slot_ids=slots,
            window=layer.window,
            ring=ring,
            logical_capacity=cache.max_seq_len,
            scale=scale,
            config=config,
        )

    def convolution(self, bcx, weight, state):
        hidden, width = weight.shape
        out = torch.empty((bcx.size(0), hidden), device=bcx.device, dtype=bcx.dtype)
        _conv_chunk[(bcx.size(0), triton.cdiv(hidden, 256))](
            bcx,
            weight,
            state,
            out,
            self.rows,
            self.offsets,
            self.slots,
            hidden,
            width,
            256,
            state.stride(1),
            state.stride(2),
            enable_fp_fusion=False,
        )
        _commit_conv[(self.slots.numel(), triton.cdiv(hidden, 64))](
            bcx,
            state,
            self.offsets,
            self.slots,
            hidden,
            width,
            64,
            triton.next_power_of_2(width),
            state.stride(1),
            state.stride(2),
            enable_fp_fusion=False,
        )
        return out
