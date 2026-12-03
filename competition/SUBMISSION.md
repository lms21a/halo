# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: opt-hf
- Model: LiquidAI/LFM3-1.7B
- The measurement category and reference point are open. The stock kit has no LFM3 row.
- Team lead: @lms21a
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

Halo can serve the dense LFM3 policy during async GRPO, including tool turns, and refresh the actor from the learner's weights. Its circular KV cache bounds the sliding layers' storage by their attention window. The learner recomputes packed convolution windows, RMSNorm intermediates and the SwiGLU product during backward. An optional AdamW optimizer keeps its moments in host memory.

## Result

GPU measurements against the December 3 competition baseline (`2e91de0e`) are pending.

## How to reproduce

The [learner recipe](../agent-docs/models/lfm3.md) and [actor and trainer launch commands](../agent-docs/infrastructure/rollout-servers.md#native-lfm3-actor) are available for development. The measured reproduction command is pending.

## What it builds on

The base model and tokenizer come from the [pinned LiquidAI LFM3 release](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/1da06bec6a819da10b54c67e5c90972b46d81871).

## Limits

The baseline and the changed checkout can both load the pinned LiquidAI learner. A live comparison against the native actor requires a separate baseline because the competition base lacks that backend. Quantized projections and caches need their own log-probability comparisons.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @lms21a, 2026-12-01
