"""Per-slot seven-tap histories, dense KV caches, and compressed per-layer KV rings."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from halo.inference.lfm3.compressed_kv import store_kv


@dataclass(slots=True)
class DenseCache:
    k_cache: torch.Tensor
    v_cache: torch.Tensor
    conv_state: torch.Tensor
    seq_lens: torch.Tensor
    k_scales: torch.Tensor | None = None
    v_scales: torch.Tensor | None = None

    def rows(self, start: int, end: int) -> DenseCache:
        return DenseCache(
            self.k_cache[:, start:end],
            self.v_cache[:, start:end],
            self.conv_state[:, start:end],
            self.seq_lens[start:end],
            None if self.k_scales is None else self.k_scales[:, start:end],
            None if self.v_scales is None else self.v_scales[:, start:end],
        )

    def store_prefill(
        self, layer: int, k: torch.Tensor, v: torch.Tensor, *, start: int = 0, prompt_lengths=None
    ) -> None:
        if k.ndim == 3:
            k, v = k.unsqueeze(0), v.unsqueeze(0)
        end, length = start + k.size(0), k.size(1)
        kc, vc = self.k_cache[layer, start:end, :length], self.v_cache[layer, start:end, :length]
        if self.k_scales is None:
            kc.copy_(k)
            vc.copy_(v)
        else:
            store_kv(k, v, kc, vc, self.k_scales[layer, start:end, :length], self.v_scales[layer, start:end, :length])

    def copy_prefix_from(self, source: DenseCache, slots: torch.Tensor, length: int) -> None:
        for layer in range(self.k_cache.size(0)):
            k = source.k_cache[layer, :, :length].index_select(0, slots)
            v = source.v_cache[layer, :, :length].index_select(0, slots)
            if source.k_scales is not None:
                k = (k.float() * source.k_scales[layer, :, :length].index_select(0, slots)[..., None]).to(
                    self.conv_state.dtype
                )
                v = (v.float() * source.v_scales[layer, :, :length].index_select(0, slots)[..., None]).to(
                    self.conv_state.dtype
                )
            self.store_prefill(layer, k, v)
        self.conv_state.copy_(source.conv_state.index_select(1, slots))
        self.seq_lens.copy_(source.seq_lens.index_select(0, slots))

    @property
    def max_slots(self) -> int:
        return int(self.seq_lens.numel())

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.conv_state.zero_()
        self.seq_lens.zero_()

    @property
    def max_seq_len(self) -> int:
        return int(self.k_cache.size(2))


@dataclass(frozen=True, slots=True)
class PrefixBatch:
    cache: DenseCache
    next_token_logits: torch.Tensor
    prompt_lengths: torch.Tensor
    input_ids: torch.Tensor

    @property
    def batch_size(self) -> int:
        return int(self.prompt_lengths.numel())


@dataclass
class LFM3HybridCache:
    k_cache: tuple[torch.Tensor, ...]
    v_cache: tuple[torch.Tensor, ...]
    conv_state: torch.Tensor
    seq_lens: torch.Tensor
    k_scales: tuple[torch.Tensor, ...]
    v_scales: tuple[torch.Tensor, ...]
    max_seq_len: int
    windows: tuple[int, ...]
    prompt_cache: LFM3HybridCache | None = None
    repeats: int = 1
    circular: bool = True

    @classmethod
    def allocate(
        cls, engine, *, max_slots, max_seq_len, repeated_prompt=None, int4=False, circular=True, compressed=True
    ):
        fields = [[], [], [], []]
        prompt_fields = [[], [], [], []]
        repeats, prompt_len, tail_len = repeated_prompt or (1, 0, max_seq_len)
        groups = max_slots // repeats
        stored_dim = engine._head_dim // 2 if int4 else engine._head_dim
        if repeated_prompt and not compressed:
            raise ValueError("Shared immutable global prefixes require compressed KV")
        value_dtype = torch.uint8 if int4 else (torch.float8_e4m3fn if compressed else engine.dtype)
        windows = tuple(layer.attention.window for layer in engine.weights.layers if layer.attention)
        for window in windows:
            # Each global KV head stores one immutable prompt followed by one
            # private continuation per sample. Sliding rings stay per sample.
            if window:
                capacity = min(window, max_seq_len) if circular else max_seq_len
                rows = max_slots
            else:
                capacity = prompt_len + repeats * tail_len
                rows = groups
            shape = (rows, engine._num_kv_heads, capacity)
            for index, field in enumerate(fields if compressed else fields[:2]):
                value = torch.zeros(
                    (*shape, stored_dim) if index < 2 else shape,
                    device=engine.device,
                    dtype=value_dtype if index < 2 else torch.float32,
                )
                field.append(value.transpose(1, 2))
                if repeated_prompt:
                    if window:
                        prompt_capacity = min(window, prompt_len) if circular else prompt_len
                        size = (groups, engine._num_kv_heads, prompt_capacity, *value.shape[3:])
                        prompt_field = value.new_zeros(size).transpose(1, 2)
                    else:
                        prompt_field = field[-1][:, :prompt_len]
                    prompt_fields[index].append(prompt_field)
        conv = engine._new_conv_state(max_slots)
        lengths = torch.zeros(max_slots, device=engine.device, dtype=torch.int32)
        k, v, ks, vs = (tuple(field) for field in fields)
        prompt = None
        if repeated_prompt:
            pk, pv, pks, pvs = map(tuple, prompt_fields)
            prompt = cls(
                pk,
                pv,
                engine._new_conv_state(groups),
                lengths.new_zeros(groups),
                pks,
                pvs,
                prompt_len,
                windows,
                circular=circular,
            )
        return cls(k, v, conv, lengths, ks, vs, max_seq_len, windows, prompt, repeats, circular)

    def start_repeats(self):
        """Broadcast the mutable state after prefilling each distinct prompt once."""
        prompt = self.prompt_cache
        groups = prompt.max_slots
        for index, window in enumerate(self.windows):
            if window:
                for dest, source in (
                    (self.k_cache, prompt.k_cache),
                    (self.v_cache, prompt.v_cache),
                    (self.k_scales, prompt.k_scales),
                    (self.v_scales, prompt.v_scales),
                ):
                    src = source[index]
                    dest[index].unflatten(0, (groups, self.repeats))[:, :, : src.size(1)].copy_(src[:, None])
        self.conv_state.unflatten(1, (groups, self.repeats)).copy_(prompt.conv_state.unsqueeze(2))
        self.seq_lens.view(groups, self.repeats).copy_(prompt.seq_lens[:, None])

    @property
    def max_slots(self):
        return self.seq_lens.numel()

    def rows(self, start, end):
        k, v, ks, vs = (
            tuple(t[start:end] for t in field) for field in (self.k_cache, self.v_cache, self.k_scales, self.v_scales)
        )
        return type(self)(
            k,
            v,
            self.conv_state[:, start:end],
            self.seq_lens[start:end],
            ks,
            vs,
            self.max_seq_len,
            self.windows,
            circular=self.circular,
        )

    def reset(self):
        for field in (self.k_cache, self.v_cache, self.k_scales, self.v_scales):
            for value in field:
                value.zero_()
        self.conv_state.zero_()
        self.seq_lens.zero_()
        if self.prompt_cache is not None:
            self.prompt_cache.reset()

    def store_prefill(self, layer, k, v, *, start=0, prompt_lengths=None):
        if k.ndim == 3:
            k, v = k[None], v[None]
        batch, tokens, heads, dim = k.shape
        capacity = self.k_cache[layer].size(1)
        count = min(tokens, capacity)
        if tokens > capacity:
            lengths = torch.full((batch,), tokens, device=k.device) if prompt_lengths is None else prompt_lengths
            physical = torch.arange(capacity, device=k.device)[None, :]
            # Choose the last valid token at each physical position, separately
            # for each ragged prompt (padding must never replace live history).
            logical = ((lengths[:, None] - 1 - physical) // capacity) * capacity + physical
            indices = logical.clamp_min(0)[:, :, None, None].expand(batch, capacity, heads, dim)
            valid = (logical >= 0)[:, :, None, None]
            k, v = k.gather(1, indices) * valid, v.gather(1, indices) * valid
        keys = self.k_cache[layer][start : start + batch, :count]
        values = self.v_cache[layer][start : start + batch, :count]
        if self.k_scales:
            store_kv(
                k,
                v,
                keys,
                values,
                self.k_scales[layer][start : start + batch, :count],
                self.v_scales[layer][start : start + batch, :count],
            )
        else:
            keys.copy_(k)
            values.copy_(v)

    def copy_prefix_from(self, source, slots, length):
        if (
            not isinstance(source, LFM3HybridCache)
            or self.windows != source.windows
            or self.circular != source.circular
            or any(a.dtype != b.dtype for a, b in zip(self.k_cache, source.k_cache, strict=False))
        ):
            raise ValueError("Fork caches with the same LFM3 storage configuration")
        # Forks can increase logical capacity. A ring that has wrapped already
        # has the full window capacity; a shorter source has not wrapped yet.
        # Copy bytes and scales together, avoiding a dequantize/requantize cycle.
        for destinations, sources in (
            (self.k_cache, source.k_cache),
            (self.v_cache, source.v_cache),
            (self.k_scales, source.k_scales),
            (self.v_scales, source.v_scales),
        ):
            for dst, src in zip(destinations, sources, strict=True):
                count = min(length, src.size(1), dst.size(1))
                dst[:, :count].copy_(src[:, :count].index_select(0, slots))
        self.conv_state.copy_(source.conv_state.index_select(1, slots))
        self.seq_lens.copy_(source.seq_lens.index_select(0, slots))
