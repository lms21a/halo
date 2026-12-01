"""Bounded exact-token leases for consecutive tool turns on a single actor policy."""

from collections import OrderedDict
from dataclasses import replace

from halo.inference.lfm3.session import GenerationSession
from halo.inference.lfm3.tokens import GeneratedTokens


def match_prefix_slots(prompts, prefixes):
    """Assign each parked slot once, preferring the longest proper prefix then the most recent slot."""
    recency = {slot: index for index, slot in enumerate(prefixes)}
    candidates = sorted(prefixes, key=lambda slot: (len(prefixes[slot]), recency[slot]), reverse=True)
    matches = {}
    for row, prompt in enumerate(prompts):
        for slot in candidates:
            prefix = prefixes[slot]
            if len(prefix) < len(prompt) and tuple(prompt[: len(prefix)]) == prefix:
                matches[row] = slot
                candidates.remove(slot)
                break
    return matches


class PrefixContinuations:
    """One masked graph owns parked histories. Ordinary completions and scores use a separate graph."""

    def __init__(self, decoder, width):
        self.session = GenerationSession(
            decoder,
            max_batch_size=width,
            max_new_tokens=decoder.engine.max_model_len - 1,
            cache_len=decoder.engine.max_model_len,
        )
        self.handles = OrderedDict()
        self.policy = decoder.engine.weight_version
        self.hits = 0

    def invalidate(self):
        for handle in self.handles.values():
            self.session.release(handle)
        self.handles.clear()

    def close(self):
        self.handles.clear()
        self.session.close()

    def generate(self, prompts, sampling, seeds, policy):
        if self.session.closed:
            raise RuntimeError("The continuation session failed; prepare serving again")
        if self.policy != policy:
            self.invalidate()
            self.policy = policy
        session = self.session
        if len(prompts) > session.batch_size:
            raise ValueError("Continuation batch exceeds the reserved width")
        configs = [replace(sampling, seed=s) for s in seeds]
        # Stop tables are used only while a row is generating. Drop the previous
        # batch's vocabulary tables once all its leases have parked.
        session.reset_parked_stops()
        matches = match_prefix_slots(prompts, {slot: handle.prefix_token_ids for slot, handle in self.handles.items()})
        used = set(matches.values())
        free = [slot for slot in range(session.batch_size) if slot not in self.handles]
        evictable = [slot for slot in self.handles if slot not in used]
        cold = [row for row in range(len(prompts)) if row not in matches]
        slots = free + evictable
        placements = {**matches, **dict(zip(cold, slots[: len(cold)], strict=True))}
        try:
            for row in cold:
                slot = placements[row]
                if handle := self.handles.pop(slot, None):
                    session.release(handle)
            if matches:
                rows = list(matches)
                # Serial replay consumes the last sampled token exactly once
                # and appends only the new tool suffix. The CUDA graph already
                # covers this fixed width for any suffix length.
                session.resume(
                    [self.handles.pop(matches[r]) for r in rows],
                    [prompts[r] for r in rows],
                    [configs[r] for r in rows],
                    mode="serial",
                )
            if cold:
                session.admit(
                    [prompts[r] for r in cold], [configs[r] for r in cold], slots=[placements[r] for r in cold]
                )
            finished = {}
            while len(finished) < len(prompts):
                for result in session.poll(steps=min(sampling.max_new_tokens, session.decoder.finish_check_interval)):
                    finished[result.handle.slot] = result
                    self.handles[result.handle.slot] = result.handle
            self.hits += len(matches)
            ordered = [finished[placements[row]] for row in range(len(prompts))]
            return [
                GeneratedTokens(
                    list(result.token_ids), list(result.logprobs), "length" if result.finish_reason == 3 else "stop"
                )
                for result in ordered
            ]
        except Exception:
            # The cache may contain a partially appended multi-layer suffix.
            # Close it before any other request can reuse its handles.
            self.close()
            raise
