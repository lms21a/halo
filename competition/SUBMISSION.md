# Packed LFM3 text SFT on RTX PRO 6000 Blackwell

Team lead: @lms21a

We submit `LiquidAI/LFM3-1.7B` for `opt-hf`, category `sft-step-time`. The final code is on branch `optimization` of the public fork `lms21a/halo`, and the public writeup is live at [lfm3-blackwell-sft-optimization](https://huggingface.co/spaces/lukas-slif/lfm3-blackwell-sft-optimization).

## What changed

Packed rows contain independent documents. We pass their boundaries to variable-length FlashAttention and check them in the gated convolution. On aligned updates we keep the feed-forward gates in FP8 and write the gradients for attention and convolution directly in the two layouts that Blackwell’s NVFP4 matrix products consume. This avoids rereading an intermediate buffer. The trainer still scores the full vocabulary and updates every weight.

## Measurement

On one RTX PRO 6000, throughput at 8K and batch one rose from 9,562 to 48,049 tokens/s (5.02×). At 32K we measured 58,017 tokens/s. Stock ran out of memory there. We used the same packed FineWeb-Edu rows on both sides, seed 42 and three repeats after warm-up. Every shared point passed the loss, layout and update checks. See the [writeup](WRITEUP.md) and [measurement records](development/lfm3-step-profile/blackwell/).

## Reproduction

In the Blackwell image, read the command once from the optimized checkout. Run it from either checkout for one 8K launch.

```bash
cmd=$(python -c 'import yaml; print(yaml.safe_load(open("competition/submission.yaml"))["run"]["command"])')
bash -c "$cmd"
```

For the paired comparison use the [driver](../scripts/benchmarks/lfm3/rtx_pro_6000.py) as shown in the writeup.

## Credit and scope

We used LiquidAI’s pinned weights, tokenizer and modeling code, our SimplePT learner and kernels, Halo’s Liger integration and Liger’s normalization and loss kernels. The [manifest](submission.yaml) lists the versions and experimental dependencies. We measured single-GPU text training. The gradient scales target this checkpoint and token-mean loss. The short runs do not establish convergence.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
