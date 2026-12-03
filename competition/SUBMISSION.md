# LFM3 text SFT

Team lead: @lms21a

This project enters `opt-hf` in the `sft-step-time` category with `LiquidAI/LFM3-1.7B`. The public submission branch is undecided.

The single-GPU SFT recipe uses LiquidAI's text decoder, including its gated short convolutions and sliding-window attention. Halo fuses the SiLU activation and gate product in each decoder MLP. The backward pass recomputes SiLU from the saved gate and preserves BF16 rounding. A second kernel rotates queries and keys together using the release tables for full and sliding attention. Both revisions use the release RMSNorm and cross-entropy.

## Measurement

GPU validation and step-time results are pending. The [development benchmark](../scripts/benchmarks/lfm3/compare.py) compares one sequence length and batch size against unmodified Halo using the same packed FineWeb-Edu rows. The judged reproduction command is pending.

## What it builds on

The model, tokenizer and modeling code come from [LiquidAI's pinned release](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/1da06bec6a819da10b54c67e5c90972b46d81871). The MLP and rotary fusions follow the team's SimplePT LFM3 learner (commit `fee259a`). SimplePT uses Liger Kernel's paired Q/K layout. Halo supplies the family patching and kernel warmup. This work covers the text model on one GPU.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
