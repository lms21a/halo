"""Batched native decoding and sampling probabilities for Halo rollouts."""

import math
from collections.abc import Sequence

import torch

from halo.inference.lfm3.sampling import RowSampler
from halo.inference.lfm3.tokens import GeneratedTokens, SamplingConfig, apply_sequence_stops, flatten_token_batches


def processed_logprobs(logits, *, temperature, top_k, top_p, min_p, seen, repetition_penalty):
    """vLLM sampling order. Greedy responses expose their unscaled post-penalty distribution."""
    values = logits.float()
    if seen is not None:
        penalized = torch.where(values < 0, values * repetition_penalty, values / repetition_penalty)
        values = torch.where(seen, penalized, values)
    if temperature == 0:
        return values.log_softmax(dim=-1)
    values = values / temperature
    if min_p:
        values = values.masked_fill(values < values.amax(dim=-1, keepdim=True) + math.log(min_p), -torch.inf)
    if 0 < top_k < values.shape[1]:
        threshold = values.topk(top_k, dim=-1).values[:, -1:]
        values = values.masked_fill(values < threshold, -torch.inf)
    if top_p < 1:
        # Remove the low-probability tail while retaining the token crossing top_p.
        ordered, indices = values.sort(dim=-1)
        remove = ordered.softmax(dim=-1).cumsum(dim=-1) <= 1 - top_p
        remove[:, -1] = False
        values = torch.empty_like(values).scatter_(1, indices, ordered.masked_fill(remove, -torch.inf))
    return values.log_softmax(dim=-1)


@torch.inference_mode()
def generate_batch(
    self,
    prompts: Sequence[Sequence[int]],
    *,
    max_new_tokens: int,
    temperature: float = 1.0,
    top_p: float = 1.0,
    top_k: int = 0,
    min_p: float = 0.0,
    repetition_penalty: float = 1.0,
    seed: int | Sequence[int] = 0,
    stop_token_ids: Sequence[int] = (),
    stop_token_sequences: Sequence[Sequence[int]] = (),
    num_return_sequences: int = 1,
    top_logprobs: int = 0,
    ignore_eos: bool = False,
) -> list[GeneratedTokens]:
    """Return prompt-major samples including each sampled stopping token and its processed log probability."""
    self._require_valid_weights()
    decoder = self._cuda_decoder
    if decoder is None:
        raise ValueError("Native LFM3 generation requires a CUDA decoder")
    internal = self._prefix_reuse.session if self._prefix_reuse is not None else None
    if decoder._active_session is not None and decoder._active_session is not internal:
        raise RuntimeError("Close the native generation session before calling generate_batch")
    vocab = self.config.vocab_size
    repeats = num_return_sequences
    if type(repeats) is not int or repeats < 1 or not prompts or any(len(prompt) == 0 for prompt in prompts):
        raise ValueError("A nonempty prompt batch and a positive num_return_sequences are required")
    if type(top_k) is not int or type(top_logprobs) is not int or not 0 <= top_logprobs <= min(20, vocab):
        raise ValueError("top_k must be an integer and top_logprobs must be between zero and min(20, vocab_size)")
    if top_k == -1:
        top_k = 0
    sampling = SamplingConfig(
        temperature=temperature,
        ignore_eos=ignore_eos,
        top_k=top_k,
        min_p=min_p,
        top_p=top_p,
        repetition_penalty=repetition_penalty,
        max_new_tokens=max_new_tokens,
        stop_token_sequences=tuple(map(tuple, stop_token_sequences)),
        stop_token_ids=tuple(stop_token_ids),
    )
    for tokens in (*prompts, stop_token_ids, *stop_token_sequences):
        if any(type(t) is not int or not 0 <= t < vocab for t in tokens):
            raise ValueError("Token ID outside the LFM3 model vocabulary")
    device = self.device
    longest = max(map(len, prompts))
    capacity = longest + max_new_tokens
    if capacity > self.max_model_len:
        raise ValueError(f"Prompt and generation require {capacity} tokens, max_model_len is {self.max_model_len}")
    count = len(prompts) * repeats
    bases = [seed + i * repeats for i in range(len(prompts))] if type(seed) is int else list(seed)
    if len(bases) != len(prompts) or any(type(s) is not int for s in bases):
        raise ValueError("seed must be one integer or one integer per input prompt")
    seed_rows = [(s + r) & 0x7FFFFFFFFFFFFFFF for s in bases for r in range(repeats)]
    output_count = count
    if self._serving_width is not None:
        if count > self._serving_width:
            raise ValueError(
                f"The request needs {count} rows, exceeding the reserved serving width {self._serving_width}"
            )
        if (
            self._prefix_reuse is not None
            and not top_logprobs
            and not top_k
            and not min_p
            and top_p == 1
            and repetition_penalty == 1
            and not stop_token_sequences
            and repeats == 1
        ):
            return self._prefix_reuse.generate(prompts, sampling, seed_rows, self.weight_version)
        # Keep stable shapes and graph addresses without pretending inactive
        # rows are training samples. Duplicate a one-token row for unused slots.
        prompts = [p for p in prompts for _ in range(repeats)] + [[self.config.pad_token_id]] * (
            self._serving_width - count
        )
        seed_rows.extend([0] * (self._serving_width - count))
        repeats, count = 1, self._serving_width
        capacity = self.max_model_len
    seeds = torch.tensor(seed_rows, device=device)
    inputs, offsets, longest = flatten_token_batches(prompts, device=device)
    share = decoder._repeated_prompt(repeats, longest, max_new_tokens)
    entry = (
        decoder._get_graph(count, capacity, masked=decoder.adaptive_batching or bool(share), repeated_prompt=share)
        if max_new_tokens > 1 or self._serving_width is not None
        else None
    )
    prompt_cache = None
    if entry is not None:
        prompt_cache = entry.cache if repeats == 1 else entry.cache.prompt_cache if share else None
    if self._quantized_serving_cache is not None:
        for i, prompt in enumerate(prompts):
            entry.logits[i].copy_(self._serving_prompt(i, prompt)[0])
        logits = entry.logits
    else:
        prefix = self.prefill(
            inputs,
            offsets,
            longest,
            cache=prompt_cache,
            max_prefill_tokens=decoder.max_prefill_tokens,
            logits_buffer=entry.logits if entry is not None and repeats == 1 else None,
        )
        if entry is not None and repeats > 1:
            if share:
                entry.cache.start_repeats()
            else:
                source = torch.arange(len(prompts), device=device).repeat_interleave(repeats)
                entry.cache.copy_prefix_from(prefix.cache, source, longest)
        logits = (
            prefix.next_token_logits if repeats == 1 else prefix.next_token_logits.repeat_interleave(repeats, dim=0)
        )
    sampler = RowSampler(logits)
    filtered = bool(top_logprobs) or repetition_penalty != 1 or (temperature > 0 and (top_k or top_p < 1 or min_p))
    temperatures = torch.full(
        (count,), float(temperature if not filtered else int(temperature > 0)), dtype=torch.float32, device=device
    )
    seen = None
    if repetition_penalty != 1:
        seen = torch.zeros((count, vocab), dtype=torch.bool, device=device)
        for i, prompt in enumerate(prompts):
            seen[i * repeats : (i + 1) * repeats, list(prompt)] = True
    ids = torch.empty((count, max_new_tokens), device=device, dtype=torch.long)
    logps = torch.empty_like(ids, dtype=torch.float32)
    heads = torch.empty((*ids.shape, top_logprobs), device=device, dtype=torch.long) if top_logprobs else None
    head_values = torch.empty_like(heads, dtype=torch.float32) if top_logprobs else None
    alive = torch.ones(count, device=device, dtype=torch.bool)
    lengths = torch.zeros(count, device=device, dtype=torch.int64)
    stopped = torch.zeros_like(alive)
    stops = torch.tensor(
        [*stop_token_ids, *(() if ignore_eos else (self.config.eos_token_id,))], device=device, dtype=torch.long
    )
    patterns = [torch.tensor(pattern, device=device) for pattern in sampling.stop_token_sequences]
    graph = entry.graph if entry is not None else None
    rows = torch.arange(count, device=device)
    for step in range(max_new_tokens):
        distribution = logits
        if filtered:
            distribution = processed_logprobs(
                logits,
                temperature=temperature,
                top_k=top_k,
                top_p=top_p,
                min_p=min_p,
                seen=seen,
                repetition_penalty=repetition_penalty,
            )
        sampled, selected = sampler.sample(distribution, seeds, lengths, temperatures, active=alive)
        ids[:, step] = sampled
        if filtered:
            selected = distribution[rows, sampled]
        logps[:, step] = selected
        if top_logprobs:
            values, indices = distribution.topk(top_logprobs, dim=-1)
            heads[:, step] = indices
            head_values[:, step] = values
        if seen is not None:
            seen[rows, sampled] = True
        lengths += alive.long()
        ended = torch.isin(sampled, stops) if stops.numel() else torch.zeros_like(alive)
        if patterns:
            ended |= apply_sequence_stops(ids[:, : step + 1], torch.zeros_like(lengths), patterns).bool()
        stopped |= ended & alive
        alive &= ~ended
        if step + 1 == max_new_tokens:
            break
        can_stop = stops.numel() or patterns
        if can_stop and (count < 16 or (step + 1) % decoder.finish_check_interval == 0):
            live_slots = alive.nonzero().flatten().tolist()
            if not live_slots:
                break
            if decoder.adaptive_batching:
                graph, _ = decoder._select_graph(entry, live_slots)
        if decoder.skip_finished_attention:
            entry.cache.seq_lens.masked_fill_(~alive, 0)
        entry.input_tokens.copy_(sampled)
        if entry.active is not None:
            entry.active.copy_(alive)
        graph.replay()
        logits = entry.logits
    ids, logps, lengths, stopped = ids.tolist(), logps.tolist(), lengths.tolist(), stopped.tolist()
    if heads is not None:
        heads, head_values = heads.tolist(), head_values.tolist()
    outputs = []
    for i, n in enumerate(lengths[:output_count]):
        ranks = (
            [
                [(token, logp) for token, logp in zip(k, v, strict=True) if math.isfinite(logp)]
                for k, v in zip(heads[i][:n], head_values[i][:n], strict=True)
            ]
            if heads is not None
            else None
        )
        outputs.append(GeneratedTokens(ids[i][:n], logps[i][:n], "stop" if stopped[i] else "length", ranks))
    return outputs
