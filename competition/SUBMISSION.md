# LFM3 text SFT

Team lead: @lms21a

This project enters `opt-hf` in the `sft-step-time` category with `LiquidAI/LFM3-1.7B`. The public submission branch is undecided.

The single-GPU SFT recipe uses LiquidAI's text decoder, including its gated short convolutions and sliding-window attention. Halo applies PyTorch fused RMSNorm to the decoder and the attention layers through its Liger integration. Cross-entropy stays the same on both sides of the comparison.

## Measurement

GPU validation and step-time results are pending. The [development benchmark](../scripts/benchmarks/lfm3/compare.py) compares one sequence length and batch size against unmodified Halo using the same packed FineWeb-Edu rows. The judged reproduction command is pending.

## What it builds on

The model, tokenizer and modeling code come from [LiquidAI's pinned release](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/1da06bec6a819da10b54c67e5c90972b46d81871). The RMSNorm implementation comes from Halo's existing kernel integration at the competition base. This work covers the text model on one GPU.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
