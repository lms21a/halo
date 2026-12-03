# Submission

<!-- One page at most. This file says in words what submission.yaml says in fields, so keep the two in step:
update this file in the same commit as the manifest, and state no number here that the manifest does not hold. -->

## Track

- Track: `opt-hf` (Hugging Face optimization), category `async-rl`
- Primary model: `Qwen/Qwen3.5-2B`
- Second model: `Qwen/Qwen3.5-4B`
- Team lead: @lms21a
- Branch of the public fork that holds the final code: <!-- for example work -->

## What changed and why

The goal is to train more samples per second per GPU in async GRPO, counting both learner and rollout GPUs. Each model will be compared with its own run on stock Halo using the same GPU layout, data, seed and sampling settings.

## Result

GPU measurements against the December 3 competition baseline (`2e91de0e`) are pending.

## How to reproduce

The competition kit has no async GRPO row for either checkpoint. A custom reproduction command is pending. [Competition benchmark guide](../README.md#measuring-an-optimization)

## What it builds on

The models and tokenizers come from Qwen's pinned releases. [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B/tree/15852e8c16360a2fea060d615a32b45270f8a8fc) · [Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B/tree/851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a)

## Limits

Live rollouts and weight updates still need GPU verification on both sizes. The throughput comparison will also check reward, generation length and the gap between learner and rollout log probabilities.

## Acknowledgment

<!-- Filled once per participant, after reading the Competition Terms and the README of this branch. -->

- Rules read and accepted by: @lms21a, 2026-12-01
