"""Packed token batches, sampling controls, and aligned rollout records."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import torch


@dataclass(frozen=True, slots=True)
class SamplingConfig:
    temperature: float = 1.0
    top_k: int = 0
    top_p: float = 1.0
    min_p: float = 0.0
    repetition_penalty: float = 1.0
    max_new_tokens: int = 256
    stop_token_ids: tuple[int, ...] = ()
    return_logprobs: bool = True
    seed: int = 0
    ignore_eos: bool = False
    stop_token_sequences: tuple[tuple[int, ...], ...] = ()
    stop_table: Any = None
    behavior_topk: int = 0
    behavior_samples: int = 0

    def __post_init__(self) -> None:
        if type(self.max_new_tokens) is not int or type(self.top_k) is not int:
            raise ValueError("max_new_tokens and top_k must be integers")
        if not all(math.isfinite(v) for v in (self.temperature, self.top_p, self.repetition_penalty, self.min_p)):
            raise ValueError("Sampling settings must be finite")
        if not 0 <= self.min_p <= 1:
            raise ValueError("min_p must lie in [0, 1]")
        if self.temperature < 0:
            raise ValueError("temperature must be >= 0")
        if self.top_k < 0:
            raise ValueError("top_k must be 0 or positive")
        if not 0.0 < self.top_p <= 1.0:
            raise ValueError("top_p must be in (0, 1]")
        if self.repetition_penalty <= 0.0:
            raise ValueError("repetition_penalty must be > 0")
        if self.max_new_tokens <= 0:
            raise ValueError("max_new_tokens must be > 0")
        if type(self.behavior_topk) is not int or not 0 <= self.behavior_topk <= 128:
            raise ValueError("behavior_topk must be an integer between 0 and 128")
        if type(self.behavior_samples) is not int or not 0 <= self.behavior_samples <= 128:
            raise ValueError("behavior_samples must be an integer between 0 and 128")
        if self.behavior_topk and self.behavior_samples:
            raise ValueError("Choose behavior_topk or behavior_samples, not both")
        if (self.behavior_topk or self.behavior_samples) and (
            not self.return_logprobs
            or self.temperature != 1.0
            or self.top_k
            or self.min_p
            or self.top_p != 1.0
            or self.repetition_penalty != 1.0
        ):
            raise ValueError("behavior_topk/behavior_samples require actual full-support temperature-1 logprobs")
        if any(not sequence for sequence in self.stop_token_sequences):
            raise ValueError("Stop token sequences must be nonempty")


def flatten_token_batches(
    input_ids: Sequence[Sequence[int]], *, device: str | torch.device | None = None
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Convert a Python batch of token IDs into the packed prefill format."""
    if not input_ids:
        raise ValueError("input_ids must contain at least one prompt")
    resolved_device = torch.device(device or "cpu")
    lengths = [len(item) for item in input_ids]
    if any(length <= 0 for length in lengths):
        raise ValueError("empty prompts are not supported")
    flat = torch.tensor([token for item in input_ids for token in item], device=resolved_device, dtype=torch.long)
    cu = torch.zeros(len(lengths) + 1, device=resolved_device, dtype=torch.int32)
    cu[1:] = torch.tensor(lengths, device=resolved_device, dtype=torch.int32).cumsum(0)
    return flat, cu, max(lengths)


def apply_sequence_stops(history, reasons, patterns):
    """Match generated-token suffixes, retaining stop tokens and their logprobs."""
    for pattern in patterns:
        if history.shape[1] >= pattern.numel():
            match = (history[:, -pattern.numel() :] == pattern).all(dim=1)
            reasons = torch.where((reasons == 0) & match, 2, reasons)
    return reasons


@dataclass(frozen=True, slots=True)
class BehaviorTopK:
    """Unfiltered sampler head, aligned with generated tokens; normally CPU tensors."""

    token_ids: torch.Tensor
    logprobs: torch.Tensor

    def __post_init__(self):
        if self.token_ids.ndim != 2 or self.token_ids.shape != self.logprobs.shape:
            raise ValueError("Behavior head IDs/logprobs must be aligned [tokens, k] tensors")
        if self.token_ids.dtype not in (torch.int32, torch.int64) or self.logprobs.dtype != torch.float32:
            raise ValueError("Behavior head requires integer IDs and FP32 logprobs")


@dataclass(frozen=True, slots=True)
class BehaviorSamples:
    """Independent draws with replacement from each generated token's sampler.

    Rows align with completion positions. Duplicates retain their multiplicity;
    logprobs are actual sampler probabilities, not normalized over these draws.
    """

    token_ids: torch.Tensor
    logprobs: torch.Tensor

    def __post_init__(self):
        if self.token_ids.ndim != 2 or self.token_ids.shape != self.logprobs.shape:
            raise ValueError("Behavior sample IDs/logprobs must be aligned [tokens, k] tensors")
        if self.token_ids.dtype not in (torch.int32, torch.int64) or self.logprobs.dtype != torch.float32:
            raise ValueError("Behavior samples require integer IDs and FP32 logprobs")
        if not 1 <= self.token_ids.size(1) <= 128:
            raise ValueError("Behavior samples require between 1 and 128 draws per token")


@dataclass(frozen=True, slots=True)
class GeneratedTokens:
    token_ids: list[int]
    logprobs: list[float]
    finish_reason: str
    top_logprobs: list[list[tuple[int, float]]] | None = None
