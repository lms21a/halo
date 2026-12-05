# LFM3 text SFT

Team lead: @lms21a

This project enters `opt-hf` in the `sft-step-time` category with `LiquidAI/LFM3-1.7B`. The public submission branch is undecided.

The single-GPU SFT recipe uses LiquidAI's text decoder, including its gated short convolutions and sliding-window attention. Halo fuses the SiLU activation and gate product in each decoder MLP. The development benchmark keeps the forward projections in BF16, saves the gates in INT8 groups of 128 and uses tensor-scaled E4M3 for the MLP backward products. An optional kernel computes both input projections and SwiGLU together. The MLP packs the two projection weights directly into one E4M3 backward operand. A second kernel rotates queries and keys together using the release tables for full and sliding attention. The RTX PRO preset uses FlexAttention on long packed updates and checkpoints selected sublayers at the longest length it fits.

The default comparison uses release cross-entropy. Optional memory experiments fuse the head and cross-entropy with Liger or recompute selected MLP gate projections during backward. The fused loss can score more tokens per vocabulary projection by increasing its chunk budget. Halo can fuse the width-seven convolution with its gates and checkpoint selected convolutions or the attention sublayers.

The Blackwell MLP accumulates its gate and up projections in FP32 and saves both in FP8. On aligned multi-row updates the preset applies the NVFP4 MLP while keeping the convolution and vocabulary paths used for those batches. [MLP experiments](development/lfm3-step-profile/mlp/)

## Measurement

The [RTX PRO comparison](development/lfm3-nvfp4/) covers the standard context lengths at batch one and the largest batch stock Halo fits, plus the long-context extension. It records loss and layout checks, stock memory limits and the experimental NVFP4 backward path. The [development benchmark](../scripts/benchmarks/lfm3/compare.py) compares one sequence length and batch size against unmodified Halo using the same packed FineWeb-Edu rows. The [full-step profiles and NVFP4 comparisons](development/lfm3-step-profile/) cover forward, backward and the optimizer on the RTX PRO. The long-row recipe retains the gates in FP8 and packs the MLP and vocabulary weight gradients for native NVFP4 multiplication. The judged reproduction command is pending. The [local Ada replay](../agent-docs/models/lfm3.md#local-ada-replay) uses bounded FP8 products, a tiled full-vocabulary loss and GPU-resident AdamW. It can split packed rows between documents and checkpoint longer pieces. The [development records](development/lfm3-ada/) include each packing and failed trial.

## What it builds on

The model, tokenizer and modeling code come from [LiquidAI's pinned release](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/1da06bec6a819da10b54c67e5c90972b46d81871). The MLP and rotary fusions follow the team's SimplePT LFM3 learner (commit `fee259a`). The training convolution adapts SimplePT's gated depthwise kernel to the release's seven taps and batched document IDs. The experimental precision modes come from the team's SimplePT commit `7145e1e`. SimplePT uses Liger Kernel's paired Q/K layout. The long-row preset uses Liger's affine RMSNorm backward kernel with a separate, uninitialized input-gradient buffer. Halo supplies the family patching and kernel warmup. Optional host moment storage uses the team's earlier Halo fused AdamW implementation. A byte budget selects which moment pairs stay on the host. A separate GPU precision experiment uses the non-paged 8-bit AdamW in bitsandbytes 0.49.2. This work covers the text model on one GPU.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
