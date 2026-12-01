"""Bounded-memory greedy and categorical sampling for BF16/FP16 rollouts."""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _partial_sample(
    L,
    SCORE,
    INDEX,
    MAXIMUM,
    TOTAL,
    SEED,
    V: tl.constexpr,
    PARTS: tl.constexpr,
    TEMP: tl.constexpr,
    LOGPROBS: tl.constexpr,
    BLOCK: tl.constexpr,
    STEPS=None,
    TEMPERATURES=None,
    PER_ROW: tl.constexpr = False,
    ACTIVE=None,
):
    row, part = tl.program_id(0), tl.program_id(1)
    if ACTIVE is not None:  # noqa: SIM102 - specialize away the missing pointer before its load
        if not tl.load(ACTIVE + row):
            return
    col = part * BLOCK + tl.arange(0, BLOCK)
    logits = tl.load(L + row * V + col, col < V, other=-float("inf")).to(tl.float32)
    if PER_ROW:
        temperature = tl.load(TEMPERATURES + row)
        score = logits
        if temperature > 0:
            seed = (
                tl.load(SEED + row).to(tl.uint64) + tl.load(STEPS + row).to(tl.uint64) * 0x9E3779B97F4A7C15
            ) & 0x7FFFFFFFFFFFFFFF
            uniform = tl.maximum(tl.rand(seed, col), 1.0e-30)
            score = logits / tl.maximum(temperature, 1.0e-30) - tl.log(-tl.log(uniform))
    elif TEMP > 0:
        uniform = tl.maximum(tl.rand(SEED, row * V + col), 1.0e-30)
        score = logits / TEMP - tl.log(-tl.log(uniform))
    else:
        score = logits
    maximum_score = tl.max(score, 0)
    index = tl.min(tl.where((score == maximum_score) & (col < V), col, 2147483647), 0)
    offset = row * PARTS + part
    tl.store(SCORE + offset, maximum_score)
    tl.store(INDEX + offset, index)
    if LOGPROBS:
        if PER_ROW:
            temperature = tl.load(TEMPERATURES + row)
            logits = logits / tl.where(temperature > 0, temperature, 1.0)
        maximum = tl.max(logits, 0)
        total = tl.sum(tl.exp(logits - tl.where(maximum == -float("inf"), 0.0, maximum)), 0)
        tl.store(MAXIMUM + offset, maximum)
        tl.store(TOTAL + offset, total)


@triton.jit
def _finish_sample(
    L,
    SCORE,
    INDEX,
    MAXIMUM,
    TOTAL,
    TOKENS,
    LOGP,
    V: tl.constexpr,
    PARTS: tl.constexpr,
    LOGPROBS: tl.constexpr,
    BLOCK: tl.constexpr,
    ACTIVE=None,
    TEMPERATURES=None,
):
    row = tl.program_id(0)
    if ACTIVE is not None:  # noqa: SIM102 - specialize away the missing pointer before its load
        if not tl.load(ACTIVE + row):
            tl.store(TOKENS + row, 0)
            if LOGPROBS:
                tl.store(LOGP + row, 0.0)
            return
    part = tl.arange(0, BLOCK)
    offset = row * PARTS + part
    scores = tl.load(SCORE + offset, part < PARTS, other=-float("inf"))
    indices = tl.load(INDEX + offset, part < PARTS, other=2147483647)
    best = tl.max(scores, 0)
    token = tl.min(tl.where(scores == best, indices, 2147483647), 0)
    tl.store(TOKENS + row, token)
    if LOGPROBS:
        maxima = tl.load(MAXIMUM + offset, part < PARTS, other=-float("inf"))
        sums = tl.load(TOTAL + offset, part < PARTS, other=0)
        maximum = tl.max(maxima, 0)
        total = tl.sum(sums * tl.exp(maxima - maximum), 0)
        selected = tl.load(L + row * V + token).to(tl.float32)
        if TEMPERATURES is not None:
            temperature = tl.load(TEMPERATURES + row)
            selected = selected / tl.where(temperature > 0, temperature, 1.0)
        tl.store(LOGP + row, selected - (maximum + tl.log(total)))


class RowSampler:
    """Reusable full-support sampler with a separate RNG stream per request.

    Seeds and generated-token positions travel with a request, so replacing a
    neighboring slot or changing the polling interval cannot advance its RNG.
    """

    def __init__(self, logits):
        self.batch, self.vocab = logits.shape
        self.parts = triton.cdiv(self.vocab, 4096)
        self.scores = torch.empty((self.batch, self.parts), device=logits.device, dtype=torch.float32)
        self.indices = torch.empty_like(self.scores, dtype=torch.int32)
        self.maxima = torch.empty_like(self.scores)
        self.totals = torch.empty_like(self.scores)
        self.tokens = torch.empty(self.batch, device=logits.device, dtype=torch.long)
        self.logprobs = torch.empty(self.batch, device=logits.device, dtype=torch.float32)

    def sample(self, logits, seeds, steps, temperatures, active=None):
        _partial_sample[(self.batch, self.parts)](
            logits,
            self.scores,
            self.indices,
            self.maxima,
            self.totals,
            seeds,
            self.vocab,
            self.parts,
            1.0,
            True,
            4096,
            steps,
            temperatures,
            True,
            active,
            num_warps=8,
        )
        _finish_sample[(self.batch,)](
            logits,
            self.scores,
            self.indices,
            self.maxima,
            self.totals,
            self.tokens,
            self.logprobs,
            self.vocab,
            self.parts,
            True,
            triton.next_power_of_2(self.parts),
            active,
            temperatures,
        )
        return self.tokens, self.logprobs


@triton.jit
def _head_logprobs(L, SELECTED, LOGP, VALUES, OUT, V: tl.constexpr, K: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, BLOCK)
    selected = tl.load(SELECTED + row)
    log_z = tl.load(L + row * V + selected).to(tl.float32) - tl.load(LOGP + row)
    values = tl.load(VALUES + row * K + col, col < K, 0).to(tl.float32)
    tl.store(OUT + row * K + col, values - log_z, col < K)


def behavior_topk(logits, selected, logprobs, k):
    """Capture a sparse distribution without changing the categorical draw.

    Reuse the sampler's partition function through its selected-token logprob.
    The head is metadata; it never filters the distribution being sampled.
    """
    if not 0 < k <= min(logits.size(1), 128):
        raise ValueError("Behavior head exceeds the vocabulary or supported size")
    values, ids = torch.topk(logits, k, dim=-1, sorted=True)
    probs = torch.empty(values.shape, dtype=torch.float32, device=logits.device)
    _head_logprobs[(logits.size(0),)](
        logits, selected, logprobs, values, probs, logits.size(1), k, triton.next_power_of_2(k)
    )
    return ids, probs


@triton.jit
def _correction_masses(
    L, SELECTED, LOGP, MASS, V: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr, ACTIVE=None
):
    row, part = tl.program_id(0), tl.program_id(1)
    if ACTIVE is not None:  # noqa: SIM102 - specialize away the missing pointer before its load
        if not tl.load(ACTIVE + row):
            return
    col = part * BLOCK + tl.arange(0, BLOCK)
    token = tl.load(SELECTED + row)
    log_z = tl.load(L + row * V + token).to(tl.float32) - tl.load(LOGP + row)
    z = tl.load(L + row * V + col, col < V, other=-float("inf")).to(tl.float32)
    tl.store(MASS + row * PARTS + part, tl.sum(tl.exp(z - log_z), 0))


@triton.jit
def _correction_draws(
    L,
    SELECTED,
    LOGP,
    MASS,
    IDS,
    QLP,
    SEEDS,
    STEPS,
    V: tl.constexpr,
    PARTS: tl.constexpr,
    K: tl.constexpr,
    PART_BLOCK: tl.constexpr,
    BLOCK: tl.constexpr,
    PER_ROW: tl.constexpr,
    ACTIVE=None,
):
    row, draw = tl.program_id(0), tl.program_id(1)
    if ACTIVE is not None:  # noqa: SIM102 - specialize away the missing pointer before its load
        if not tl.load(ACTIVE + row):
            return
    if PER_ROW:
        seed, step = tl.load(SEEDS + row).to(tl.uint64), tl.load(STEPS + row).to(tl.uint64)
    else:
        seed = tl.cast(SEEDS, tl.uint64) + (row.to(tl.uint64) + 1) * 0x517CC1B727220A95
        step = tl.cast(STEPS, tl.uint64)
    # A separate Philox key from the completion sampler; no global RNG changes.
    key = ((seed + step * 0x9E3779B97F4A7C15) ^ 0x6C8E9CF570932BD5) & 0x7FFFFFFFFFFFFFFF
    part = tl.arange(0, PART_BLOCK)
    masses = tl.load(MASS + row * PARTS + part, part < PARTS, other=0.0)
    threshold = tl.rand(key, draw * 2) * tl.sum(masses, 0)
    cumulative = tl.cumsum(masses, 0)
    chosen = tl.min(tl.where((cumulative > threshold) & (part < PARTS), part, PARTS), 0)
    # Roundoff at the upper endpoint selects the last positive-mass tile.
    chosen = tl.minimum(chosen, tl.max(tl.where(masses > 0, part, 0), 0))
    col = chosen * BLOCK + tl.arange(0, BLOCK)
    z = tl.load(L + row * V + col, col < V, other=-float("inf")).to(tl.float32)
    probabilities = tl.exp(z - tl.max(z, 0))
    threshold = tl.rand(key, draw * 2 + 1) * tl.sum(probabilities, 0)
    token = tl.min(tl.where((tl.cumsum(probabilities, 0) > threshold) & (col < V), col, V), 0)
    token = tl.minimum(token, tl.max(tl.where(probabilities > 0, col, 0), 0))
    selected = tl.load(SELECTED + row)
    log_z = tl.load(L + row * V + selected).to(tl.float32) - tl.load(LOGP + row)
    logprob = tl.load(L + row * V + token).to(tl.float32) - log_z
    tl.store(IDS + row * K + draw, token)
    tl.store(QLP + row * K + draw, logprob)


class BehaviorSampler:
    """Bounded-memory IID correction draws from the actual full-support logits.

    Hierarchical inverse-CDF sampling reads vocabulary tiles once for their
    masses, then one tile per draw. No dense probability or random-noise matrix
    is retained. Draws are with replacement and independent of the action.
    """

    def __init__(self, logits, k=8):
        if logits.ndim != 2 or not logits.is_cuda or not logits.is_contiguous():
            raise ValueError("Behavior sampling requires contiguous 2D CUDA logits")
        if type(k) is not int or not 1 <= k <= 128:
            raise ValueError("behavior_samples must be an integer between 1 and 128")
        self.batch, self.vocab = logits.shape
        self.k, self.parts = k, triton.cdiv(self.vocab, 4096)
        self.masses = torch.empty((self.batch, self.parts), dtype=torch.float32, device=logits.device)
        self.ids = torch.empty((self.batch, k), dtype=torch.int32, device=logits.device)
        self.logprobs = torch.empty_like(self.ids, dtype=torch.float32)

    def sample(self, logits, selected, logprobs, *, seed=0, step=0, seeds=None, steps=None, active=None):
        """Return reusable buffers; callers must copy before the next sample."""
        if (seeds is None) != (steps is None):
            raise ValueError("Per-request seeds and steps must be supplied together")
        _correction_masses[(self.batch, self.parts)](
            logits, selected, logprobs, self.masses, self.vocab, self.parts, 4096, active
        )
        _correction_draws[(self.batch, self.k)](
            logits,
            selected,
            logprobs,
            self.masses,
            self.ids,
            self.logprobs,
            seeds if seeds is not None else int(seed) & 0x7FFFFFFFFFFFFFFF,
            steps if steps is not None else int(step),
            self.vocab,
            self.parts,
            self.k,
            triton.next_power_of_2(self.parts),
            4096,
            seeds is not None,
            active,
            num_warps=8,
        )
        return self.ids, self.logprobs
