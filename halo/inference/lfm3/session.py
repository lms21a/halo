"""Resumable, fixed-slot native generation with continuous request admission.

A stopped request retains all tokens *except* its last sampled token in the
hybrid cache. Resuming consumes that pending token exactly once, then only the
new suffix. A fresh prompt replaces both attention and convolution history.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Sequence
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from halo.inference.lfm3.sampling import BehaviorSampler, RowSampler, behavior_topk
from halo.inference.lfm3.tokens import BehaviorSamples, BehaviorTopK, SamplingConfig, flatten_token_batches


@triton.jit
def _record_head(
    IDS, PROBS, OUT_IDS, OUT_PROBS, LENGTHS, ALIVE, K: tl.constexpr, CAP: tl.constexpr, BLOCK: tl.constexpr
):
    row = tl.program_id(0)
    if tl.load(ALIVE + row):
        length = tl.load(LENGTHS + row)
        col = tl.arange(0, BLOCK)
        offset = (row * CAP + length) * K + col
        tl.store(OUT_IDS + offset, tl.load(IDS + row * K + col, col < K, 0), col < K)
        tl.store(OUT_PROBS + offset, tl.load(PROBS + row * K + col, col < K, 0), col < K)


@triton.jit
def _record_sample(
    SAMPLED,
    LOGP,
    TOKENS,
    LOGPROBS,
    LENGTHS,
    LIMITS,
    REASONS,
    ALIVE,
    PENDING,
    INPUT,
    STOP_STATES,
    STOP_OFFSETS,
    STOP_TABLE,
    IGNORE_EOS,
    EOS: tl.constexpr,
    V: tl.constexpr,
    CAP: tl.constexpr,
):
    row = tl.program_id(0)
    if tl.load(ALIVE + row):
        token = tl.load(SAMPLED + row)
        length = tl.load(LENGTHS + row)
        tl.store(TOKENS + row * CAP + length, token)
        tl.store(LOGPROBS + row * CAP + length, tl.load(LOGP + row))
        state = tl.load(STOP_STATES + row)
        offset = tl.load(STOP_OFFSETS + row)
        value = tl.load(STOP_TABLE + offset + state * V + token)
        tl.store(STOP_STATES + row, value & 65535)
        reason = tl.where(
            (token == EOS) & ~tl.load(IGNORE_EOS + row),
            1,
            tl.where(value >= 65536, 2, tl.where(length + 1 >= tl.load(LIMITS + row), 3, 0)),
        )
        tl.store(LENGTHS + row, length + 1)
        tl.store(REASONS + row, reason)
        tl.store(ALIVE + row, reason == 0)
        tl.store(PENDING + row, reason == 0)
        tl.store(INPUT + row, token)


@dataclass(frozen=True, slots=True)
class ContinuationHandle:
    """A single-use lease on one session slot; invalid after release/close."""

    session: object
    slot: int
    version: int
    prefix_token_ids: tuple[int, ...]


@dataclass(frozen=True, slots=True)
class SessionResult:
    handle: ContinuationHandle
    prompt_token_ids: tuple[int, ...]
    token_ids: tuple[int, ...]
    logprobs: tuple[float, ...] | None
    finish_reason: int
    behavior_topk: BehaviorTopK | None = None
    behavior_samples: BehaviorSamples | None = None


@dataclass
class _Request:
    prompt: tuple[int, ...]
    sampling: SamplingConfig
    version: int
    delivered: bool = False
    handle: ContinuationHandle | None = None


class GenerationSession:
    """Own one reusable CUDA cache and admit work into individually free rows.

    ``poll`` advances at most ``steps`` tokens and returns newly finished rows.
    Call ``resume`` with an exact extended prefix, or ``release`` and ``admit``
    for a fresh context. Other live rows retain their state during either action.
    Sampling supports greedy/full categorical draws and token or ASCII text
    stops. Filtered sampling continues to use the ordinary engine.generate API.
    """

    @torch.inference_mode()
    def __init__(
        self,
        decoder,
        *,
        max_batch_size: int,
        max_new_tokens: int,
        cache_len: int | None = None,
        behavior_topk: int = 0,
        behavior_samples: int = 0,
    ):
        if decoder._active_session is not None:
            raise RuntimeError("A native generation session is already open")
        if type(max_batch_size) is not int or max_batch_size <= 0:
            raise ValueError("max_batch_size must be a positive integer")
        if type(max_new_tokens) is not int or max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be a positive integer")
        self.decoder, self.engine = decoder, decoder.engine
        self.batch_size, self.max_new_tokens = max_batch_size, max_new_tokens
        if type(behavior_topk) is not int or not 0 <= behavior_topk <= min(128, self.engine.config.vocab_size):
            raise ValueError("behavior_topk must be an integer between 0 and min(vocab, 128)")
        self.behavior_topk = behavior_topk
        if type(behavior_samples) is not int or not 0 <= behavior_samples <= 128:
            raise ValueError("behavior_samples must be an integer between 0 and 128")
        self.behavior_samples = behavior_samples
        self.entry = decoder._get_graph(max_batch_size, cache_len or self.engine.max_model_len, masked=True)
        self.entry.active.zero_()
        self.entry.cache.seq_lens.zero_()
        self._first_token_events = {}
        self._armed_first_samples = []
        self.requests: list[_Request | None] = [None] * max_batch_size
        self.versions = [0] * max_batch_size
        self.closed = False
        device = self.engine.device

        def rows(dtype, value=0):
            return torch.full((max_batch_size,), value, device=device, dtype=dtype)

        self.lengths = rows(torch.int32)
        self.limits = rows(torch.int32)
        self.reasons = rows(torch.int8)
        self.alive = rows(torch.bool)
        self.pending = rows(torch.bool)
        self.seeds = rows(torch.int64)
        self.temperatures = rows(torch.float32)
        self.ignore_eos = rows(torch.bool)
        self.stop_states = rows(torch.int64)
        self.stop_offsets = rows(torch.int64)
        self.tokens = torch.empty((max_batch_size, max_new_tokens), device=device, dtype=torch.long)
        self.logprobs = torch.empty_like(self.tokens, dtype=torch.float32)
        self.head_ids = (
            torch.empty((max_batch_size, max_new_tokens, behavior_topk), dtype=torch.int32, device=device)
            if behavior_topk
            else None
        )
        self.head_logprobs = torch.empty_like(self.head_ids, dtype=torch.float32) if behavior_topk else None
        self.sample_ids = (
            torch.empty((max_batch_size, max_new_tokens, behavior_samples), dtype=torch.int32, device=device)
            if behavior_samples
            else None
        )
        self.sample_logprobs = torch.empty_like(self.sample_ids, dtype=torch.float32) if behavior_samples else None
        self.correction_sampler = BehaviorSampler(self.entry.logits, behavior_samples) if behavior_samples else None
        self.sampler = RowSampler(self.entry.logits)
        self.stop_table = torch.zeros(self.engine.config.vocab_size, device=device, dtype=torch.int32)
        self._stop_tables = {}
        self.stats = {
            "prefilled_tokens": 0,
            "resumed_prefix_tokens": 0,
            "appended_tokens": 0,
            "admitted_requests": 0,
            "resumed_requests": 0,
            "decode_steps": 0,
            "slot_refills": 0,
            "peak_live_slots": 0,
            "decode_row_steps": 0,
            "reserved_row_steps": 0,
            "adaptive_graph_captures": 0,
            "decode_batches": {},
        }
        decoder._active_session = self

    def _check_open(self):
        if self.closed or self.decoder._active_session is not self or self.engine._cuda_decoder is not self.decoder:
            raise RuntimeError("Native generation session is closed")

    def _validate(self, prompt, sampling):
        if sampling.behavior_topk > self.behavior_topk:
            raise ValueError("Request behavior head exceeds the session reservation")
        if sampling.behavior_samples > self.behavior_samples:
            raise ValueError("Request behavior samples exceed the session reservation")
        if not prompt:
            raise ValueError("Empty prompts are not supported")
        if any(type(t) is not int or not 0 <= t < self.engine.config.vocab_size for t in prompt):
            raise ValueError("Prompt token outside the model vocabulary")
        if len(prompt) + sampling.max_new_tokens > self.entry.cache.max_seq_len:
            raise ValueError("Request exceeds reserved session context capacity")
        if sampling.max_new_tokens > self.max_new_tokens:
            raise ValueError("Request exceeds the session generation buffer")
        if sampling.top_k or sampling.min_p or sampling.top_p != 1.0 or sampling.repetition_penalty != 1.0:
            raise ValueError("Sessions support greedy/full-support sampling without repetition penalties")
        if sampling.stop_token_sequences:
            raise ValueError("Sessions use stop_token_ids or stop_table; encode string stops with build_stop_table")
        if any(not 0 <= t < self.engine.config.vocab_size for t in sampling.stop_token_ids):
            raise ValueError("Stop token outside the model vocabulary")
        table = sampling.stop_table
        if table is not None and (
            table.ndim != 2 or table.size(1) != self.engine.config.vocab_size or table.dtype != torch.int32
        ):
            raise ValueError("stop_table must be an int32 state-by-vocabulary table")

    def reset_parked_stops(self):
        if any(request is not None and not request.delivered for request in self.requests):
            raise RuntimeError("Stop tables can be recycled only when all generation requests have parked")
        self._stop_tables.clear()
        self.stop_table = self.stop_table.new_zeros(self.engine.config.vocab_size)

    def _stop_offset(self, sampling):
        key = (id(sampling.stop_table), sampling.stop_token_ids)
        if sampling.stop_table is None and not sampling.stop_token_ids:
            return 0
        if key not in self._stop_tables:
            table = (
                torch.zeros((1, self.engine.config.vocab_size), dtype=torch.int32, device=self.engine.device)
                if sampling.stop_table is None
                else sampling.stop_table.to(self.engine.device).clone()
            )
            if sampling.stop_token_ids:
                table[:, list(sampling.stop_token_ids)] = 65536
            offset = self.stop_table.numel()
            self.stop_table = torch.cat((self.stop_table, table.reshape(-1)))
            # Hold the source alive: a later table must not reuse its Python id.
            self._stop_tables[key] = (offset, sampling.stop_table)
        return self._stop_tables[key][0]

    def _configure(self, slot, prompt, sampling):
        self.versions[slot] += 1
        self.requests[slot] = _Request(tuple(prompt), sampling, self.versions[slot])
        self.lengths[slot] = 0
        self.reasons[slot] = 0
        self.stop_states[slot] = 0
        self.limits[slot] = sampling.max_new_tokens
        self.seeds[slot] = sampling.seed & 0x7FFFFFFFFFFFFFFF
        self.temperatures[slot] = sampling.temperature
        self.ignore_eos[slot] = sampling.ignore_eos
        self.stop_offsets[slot] = self._stop_offset(sampling)
        self.alive[slot] = True
        self.pending[slot] = False
        if slot in self._first_token_events:
            self._armed_first_samples.append(self._first_token_events.pop(slot))

    @torch.inference_mode()
    def admit(
        self,
        prompts: Sequence[Sequence[int]],
        samplings: Sequence[SamplingConfig],
        *,
        slots: Sequence[int] | None = None,
    ) -> list[int]:
        self._check_open()
        if len(prompts) != len(samplings):
            raise ValueError("One sampling configuration is required per prompt")
        free = [i for i, request in enumerate(self.requests) if request is None]
        slots = list(free[: len(prompts)] if slots is None else slots)
        if len(slots) != len(prompts) or len(set(slots)) != len(slots) or any(i not in free for i in slots):
            raise ValueError("Admission requires distinct free session slots")
        work = sorted(zip(slots, prompts, samplings, strict=False))
        for _, prompt, sampling in work:
            self._validate(prompt, sampling)
        # Consecutive rows can prefill directly into cache views, with the same
        # bounded token budget as ordinary generation and no full-cache copies.
        start = 0
        while start < len(work):
            end = start + 1
            while end < len(work) and work[end][0] == work[end - 1][0] + 1:
                end += 1
            first, last = work[start][0], work[end - 1][0] + 1
            cache = self.entry.cache
            view = cache.rows(first, last)
            if self.engine._quantized_serving_cache is not None:
                for slot, prompt, _sampling in work[start:end]:
                    self.entry.logits[slot].copy_(self.engine._serving_prompt(slot, prompt, cache=cache)[0])
            else:
                flat = flatten_token_batches([p for _, p, _ in work[start:end]], device=self.engine.device)
                self.engine.prefill(
                    *flat,
                    cache=view,
                    max_prefill_tokens=self.decoder.max_prefill_tokens,
                    logits_buffer=self.entry.logits[first:last],
                )
            start = end
        for slot, prompt, sampling in work:
            self.stats["slot_refills"] += int(self.versions[slot] > 0)
            self._configure(slot, prompt, sampling)
            self.stats["prefilled_tokens"] += len(prompt)
            self.stats["admitted_requests"] += 1
        self.stats["peak_live_slots"] = max(self.stats["peak_live_slots"], sum(r is not None for r in self.requests))
        return slots

    def _request_for(self, handle):
        self._check_open()
        if handle.session is not self or not 0 <= handle.slot < self.batch_size:
            raise ValueError("Continuation handle belongs to another session")
        request = self.requests[handle.slot]
        if (
            request is None
            or request.version != handle.version
            or not request.delivered
            or request.handle is not handle
        ):
            raise ValueError("Continuation handle is stale or already consumed")
        return request

    def _select_graph(self, slots):
        captures = len(self.entry.compact_graphs)
        graph, size = self.decoder._select_graph(self.entry, slots)
        self.stats["adaptive_graph_captures"] += len(self.entry.compact_graphs) - captures
        return graph, size

    @torch.inference_mode()
    def resume(
        self,
        handles: Sequence[ContinuationHandle],
        prompts: Sequence[Sequence[int]],
        samplings: Sequence[SamplingConfig],
        *,
        mode: str = "auto",
        chunk_size: int = 128,
    ) -> None:
        """Extend leased rows. Interleaved mode can sample peers before returning.

        All results, including any completed during a handoff, are delivered by
        poll(). Automatic selection uses the existing graph for short extensions
        and the packed suffix forward for long tool replies on the FP8 LFM3 actor.
        """
        if mode not in ("auto", "serial", "chunked", "interleaved"):
            raise ValueError(f"Unknown resume mode {mode!r}")
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        supports_chunks = hasattr(self.decoder, "append_suffix_batch") and (
            self.decoder.fp8_kv or getattr(self.decoder, "int4_kv", False)
        )
        if mode in ("chunked", "interleaved") and not supports_chunks:
            raise ValueError("Chunked resume requires the native LFM3 FP8 or INT4 KV decoder")
        if not len(handles) == len(prompts) == len(samplings):
            raise ValueError("One prompt and sampling configuration is required per handle")
        if len({h.slot for h in handles}) != len(handles):
            raise ValueError("Cannot resume a handle twice")
        appends = []
        for handle, prompt, sampling in zip(handles, prompts, samplings, strict=False):
            self._request_for(handle)
            self._validate(prompt, sampling)
            prefix = handle.prefix_token_ids
            if tuple(prompt[: len(prefix)]) != prefix:
                raise ValueError("Continuation requires the exact cached token prefix")
            # The final generated token has not yet entered KV/conv state.
            appends.append((handle.slot, (prefix[-1], *prompt[len(prefix) :])))
        if not appends:
            return
        if mode == "auto":
            full_fp8 = (
                supports_chunks and self.decoder.fp8_mlp and self.decoder.fp8_operators and self.decoder.fp8_lm_head
            )
            # At both 4 and 24 resumed slots, one input favors graph replay
            # and four already favor a chunk on the reference RTX 4090.
            mode = "chunked" if full_fp8 and max(len(ids) for _, ids in appends) >= 4 else "serial"
        if mode == "serial":
            self._append_serial(appends)
            for handle, prompt, sampling in zip(handles, prompts, samplings, strict=False):
                self._configure(handle.slot, prompt, sampling)
        else:
            requests = {h.slot: (p, config) for h, p, config in zip(handles, prompts, samplings, strict=False)}
            try:
                self._append_chunked(appends, requests, chunk_size, interleaved=mode == "interleaved")
            except Exception:
                # A device error can leave a partially written cache. No old
                # handle may subsequently resume it; a fresh session can admit.
                self.close()
                raise
        for handle, prompt in zip(handles, prompts, strict=False):
            self.stats["resumed_prefix_tokens"] += len(handle.prefix_token_ids) - 1
            self.stats["appended_tokens"] += len(prompt) - len(handle.prefix_token_ids) + 1
            self.stats["resumed_requests"] += 1

    def _append_serial(self, appends):
        width = max(len(tokens) for _, tokens in appends)
        tokens_cpu = torch.zeros((width, self.batch_size), dtype=torch.long)
        mask_cpu = torch.zeros((width, self.batch_size), dtype=torch.bool)
        for slot, tokens in appends:
            tokens_cpu[: len(tokens), slot] = torch.tensor(tokens)
            mask_cpu[: len(tokens), slot] = True
        tokens_gpu, masks_gpu = tokens_cpu.to(self.engine.device), mask_cpu.to(self.engine.device)
        # Existing live rows also have pending tokens; restore their input
        # buffer after forced appends to the resumed rows.
        pending_tokens = self.entry.input_tokens.clone()
        graph, _ = self._select_graph([slot for slot, _ in appends])
        for i in range(width):
            self.entry.input_tokens.copy_(tokens_gpu[i])
            self.entry.active.copy_(masks_gpu[i])
            graph.replay()
        self.entry.input_tokens.copy_(pending_tokens)

    def _append_chunked(self, appends, requests, chunk_size, *, interleaved):
        # Bound the total work and the distance any one slot can advance.
        # Multiple writes to the same physical ring cell in one chunk race.
        cache = self.entry.cache
        if self.decoder.sliding_kv_cache:
            chunk_size = min([chunk_size, *(k.size(1) for k in cache.k_cache)])
        queue = deque((slot, tokens, 0) for slot, tokens in appends)
        budget = self.decoder.max_prefill_tokens
        reference_batch = self.decoder.compute_batch_size(self.batch_size, len(appends))
        while queue:
            decoding = self.pending.nonzero().flatten().tolist() if interleaved else []
            # Very small prefill budgets can leave no room for a mixed decode.
            mixed = interleaved and len(decoding) < budget
            if not mixed:
                decoding = []
            room = budget - len(decoding)
            work, finished = [], []
            for _ in range(len(queue)):
                slot, tokens, start = queue.popleft()
                end = min(start + chunk_size, start + room, len(tokens))
                work.append((slot, tokens[start:end]))
                room -= end - start
                if end == len(tokens):
                    finished.append(slot)
                else:
                    queue.append((slot, tokens, end))
                if room == 0:
                    break
            self.decoder.append_suffix_batch(self.entry, work, decoding, set(finished), reference_batch)
            for slot in finished:
                self._configure(slot, *requests[slot])
            if mixed:
                self._sample_step()
                self.stats["mixed_decode_tokens"] = self.stats.get("mixed_decode_tokens", 0) + len(decoding)
                self.stats["mixed_steps"] = self.stats.get("mixed_steps", 0) + 1
            self.stats["suffix_batches"] = self.stats.get("suffix_batches", 0) + 1

    @torch.inference_mode()
    def poll(self, *, steps: int | None = None) -> list[SessionResult]:
        self._check_open()
        steps = self.decoder.finish_check_interval if steps is None else steps
        if type(steps) is not int or steps <= 0:
            raise ValueError("steps must be a positive integer")
        live_slots = [i for i, r in enumerate(self.requests) if r is not None and not r.delivered]
        if not live_slots:
            return []
        graph, batch_size = self._select_graph(live_slots)
        for _ in range(steps):
            self.entry.active.copy_(self.pending)
            graph.replay()
            self._sample_step()
        self.stats["decode_steps"] += steps
        self.stats["decode_row_steps"] += batch_size * steps
        self.stats["reserved_row_steps"] += self.batch_size * steps
        batches = self.stats["decode_batches"]
        batches[str(batch_size)] = batches.get(str(batch_size), 0) + steps
        reasons = self.reasons.cpu().tolist()
        slots = [i for i, r in enumerate(self.requests) if r is not None and not r.delivered and reasons[i]]
        if not slots:
            return []
        indices = torch.tensor(slots, device=self.engine.device)
        lengths = self.lengths[indices].cpu().tolist()
        max_length = max(lengths)
        tokens = self.tokens[:, :max_length].index_select(0, indices).cpu().tolist()
        logprobs = self.logprobs[:, :max_length].index_select(0, indices).cpu().tolist()
        results = []
        for slot, length, ids, probs in zip(slots, lengths, tokens, logprobs, strict=False):
            request = self.requests[slot]
            request.delivered = True
            ids = tuple(ids[:length])
            handle = ContinuationHandle(self, slot, request.version, request.prompt + ids)
            request.handle = handle
            k = request.sampling.behavior_topk
            head = (
                BehaviorTopK(self.head_ids[slot, :length, :k].cpu(), self.head_logprobs[slot, :length, :k].cpu())
                if k
                else None
            )
            sample_k = request.sampling.behavior_samples
            samples = (
                BehaviorSamples(
                    self.sample_ids[slot, :length, :sample_k].cpu(),
                    self.sample_logprobs[slot, :length, :sample_k].cpu(),
                )
                if sample_k
                else None
            )
            results.append(
                SessionResult(
                    handle,
                    request.prompt,
                    ids,
                    tuple(probs[:length]) if request.sampling.return_logprobs else None,
                    reasons[slot],
                    head,
                    samples,
                )
            )
        return results

    def _sample_step(self):
        sampled, logp = self.sampler.sample(self.entry.logits, self.seeds, self.lengths, self.temperatures, self.alive)
        if self.behavior_topk:
            ids, probs = behavior_topk(self.entry.logits, sampled, logp, self.behavior_topk)
            _record_head[(self.batch_size,)](
                ids,
                probs,
                self.head_ids,
                self.head_logprobs,
                self.lengths,
                self.alive,
                self.behavior_topk,
                self.max_new_tokens,
                triton.next_power_of_2(self.behavior_topk),
            )
        if self.behavior_samples:
            ids, probs = self.correction_sampler.sample(
                self.entry.logits, sampled, logp, seeds=self.seeds, steps=self.lengths, active=self.alive
            )
            _record_head[(self.batch_size,)](
                ids,
                probs,
                self.sample_ids,
                self.sample_logprobs,
                self.lengths,
                self.alive,
                self.behavior_samples,
                self.max_new_tokens,
                triton.next_power_of_2(self.behavior_samples),
            )
        _record_sample[(self.batch_size,)](
            sampled,
            logp,
            self.tokens,
            self.logprobs,
            self.lengths,
            self.limits,
            self.reasons,
            self.alive,
            self.pending,
            self.entry.input_tokens,
            self.stop_states,
            self.stop_offsets,
            self.stop_table,
            self.ignore_eos,
            self.engine.config.eos_token_id,
            self.engine.config.vocab_size,
            self.max_new_tokens,
        )

        if self._armed_first_samples:
            event = torch.cuda.Event(enable_timing=True)
            event.record()
            for target in self._armed_first_samples:
                target.append(event)
            self._armed_first_samples.clear()

    def observe_first_sample(self, handle, events):
        """Append a CUDA timestamp to events when the resumed row first samples."""
        self._request_for(handle)
        self._first_token_events[handle.slot] = events

    @torch.inference_mode()
    def release(self, handle: ContinuationHandle) -> None:
        self._request_for(handle)
        self.requests[handle.slot] = None
        self._first_token_events.pop(handle.slot, None)
        self.versions[handle.slot] += 1
        self.alive[handle.slot] = False
        self.pending[handle.slot] = False
        self.entry.cache.seq_lens[handle.slot] = 0

    def close(self):
        if not self.closed:
            self.closed = True
            self.requests = [None] * self.batch_size
            if self.decoder._active_session is self:
                self.decoder._active_session = None

    def __enter__(self):
        self._check_open()
        return self

    def __exit__(self, *_):
        self.close()
