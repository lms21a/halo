# LFM3 on the RTX PRO 6000 Blackwell

Hugging Face Jobs ran the private SFT checkout on one 96 GB RTX PRO 6000 Blackwell Server Edition (SM120). The pinned model was `LiquidAI/LFM3-1.7B` at `1da06bec6a819da10b54c67e5c90972b46d81871`. Every timed comparison used batch one and the same pinned FineWeb-Edu source.

The RTX preset selects the packed MLP and fused RMSNorm for batch-one 8K and 16K rows. To replay a trainer comparison from the checkout in the Blackwell image, use a new scratch directory for each command.

```bash
python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 8192 --batch 1 --out /tmp/lfm3-8k
python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 16384 --batch 1 --out /tmp/lfm3-16k
```

## Halo SFT trainer

The Halo trainer used SDPA. Each comparison baked its packed rows once, then ran a warmup and three fresh launches per side. Rates are median training tokens per second. Memory is peak PyTorch allocation in GiB. The paired stock column uses the competition base commit.

| Context | Candidate | Paired stock | Candidate tokens/s | Candidate GiB | Compared with stock |
|---:|---|---:|---:|---:|---|
| 8,192 | Previous RTX preset | 9,794 | 11,689 | 30.28 | passed |
| 8,192 | Packed MLP prototype | 9,755 | 12,086 | 28.87 | passed |
| 8,192 | Packed MLP | 9,591 | 11,909 | 28.87 | passed |
| 8,192 | Packed MLP + fused RMSNorm | 9,600 | 13,754 | 21.95 | passed |
| 8,192 | Previous MLP + fused RMSNorm | 9,598 | 13,175 | 23.35 | passed |
| 16,384 | Previous RTX preset | OOM | 7,519 | 53.14 | stock OOM |
| 16,384 | Packed MLP + fused RMSNorm | OOM | 8,736 | 36.48 | stock OOM |

The following comparisons use the three candidate recordings from each configuration measured in the same job. Each row names the configuration used as its base.

| Context | Baseline | Candidate | Baseline tokens/s | Candidate tokens/s | Ratio | Checks |
|---:|---|---|---:|---:|---:|---|
| 8,192 | Previous RTX preset | Packed MLP prototype | 11,689 | 12,086 | 1.034× | passed |
| 8,192 | Packed MLP | Packed MLP + fused RMSNorm | 11,909 | 13,754 | 1.155× | passed |
| 8,192 | Packed MLP | Previous MLP + fused RMSNorm | 11,909 | 13,175 | 1.106× | passed |
| 16,384 | Previous RTX preset | Packed MLP + fused RMSNorm | 7,519 | 8,736 | 1.162× | passed |

## Packed development replay

The separate FlashAttention 2 loop timed synchronized steps 6 through 10 of ten full parameter updates. Each process reset the model and used a 90 GiB allocator cap. The control kept BF16 activations and used fused PyTorch AdamW. The candidate used E4M3 products, four-bit saved MLP gates, fused RMSNorm, a tiled full-vocabulary loss and GPU-resident eight-bit AdamW. All three repeats used packing seed 42. For each pair the row, position and label digest matched.

| Context | Candidate | BF16 tokens/s | Candidate tokens/s | Speed ratio | BF16 / candidate GiB | Mean loss change | Loss checks |
|---:|---|---:|---:|---:|---:|---:|---|
| 1,024 | whole row | 7,668 | 9,199 | 1.200× | 13.87 / 10.22 | +0.756% | failed |
| 2,048 | whole row | 12,017 | 17,620 | 1.466× | 17.56 / 10.35 | +0.692% | failed |
| 8,192 | whole row | 16,493 | 37,244 | 2.258× | 39.76 / 17.83 | +0.390% | passed |
| 16,384 | document split | 15,145 | 33,758 | 2.229× | 69.36 / 20.87 | +0.341% | passed |
| 16,384 | whole row | 15,145 | 33,308 | 2.199× | 69.36 / 27.80 | +0.343% | passed |

At 4K the single screening launch reached 30,373 tokens/s. At 32K it reached 32,375 tokens/s and 47.75 GiB, and the clean checkout replayed at 31,935 tokens/s in a separate job. The checkpointed BF16 control at 32K reached 12,118 tokens/s. The BF16 control with all activations retained exhausted the 90 GiB cap during warmup. The 4K and 32K speed ratios each have one paired screening launch.

The 8K and whole-row 16K candidates also ran on packing seeds 73 and 123. Their mean losses over steps 2–10 rose 0.305% to 0.465% against matched BF16 controls. Each seed and length had one launch per side. Across the three seed-42 launches at 16K, a fresh split-row process took a median 23.4 seconds including startup and warmup. The whole-row process took 21.0 seconds. Split-row replays at seeds 73 and 123 reached 31,382 and 34,151 tokens/s in a separate job. Their matched whole-row runs reached 32,716 and 35,584 tokens/s.

## Kernel comparisons

At 8K, three fresh processes with the native Blackwell scaled matrix multiply reached a median 37,202 tokens/s. The bounded Triton matrix multiply tuned on Ada reached 35,252 on the same GPU and inputs. The ratio was 1.055×, outside the reference timing noise margin.

| 8K configuration | Tokens/s | Peak GiB |
|---|---:|---:|
| Full candidate | 36,709 | 17.83 |
| Restore BF16 MLPs | 27,300 | 27.96 |
| Restore release RMSNorm | 26,013 | 24.75 |
| Restore release attention and convolution projections | 35,965 | 18.23 |
| Restore fused PyTorch AdamW | 35,547 | 21.00 |
| Use Liger fused cross-entropy, chunk multiplier 16 | 34,988 | 16.48 |
| Previous RTX MLP, convolution and loss settings in this loop | 22,245 | 28.38 |

On the same development loop, the native candidate ran at 37,202 tokens/s with FlashAttention 2 and 14,929 with SDPA in the attention screening run. FP8 fast accumulation and vocabulary chunks of 512, 2,048 and 4,096 each landed within 1% of the standard 1,024-token chunk in a single run.

## Records

At 16K, stock Halo exhausted memory before it could produce a rate. The stock comparison writes its report and returns a nonzero status at this shape. The three candidate recordings from each preset supply the direct comparison. The 1K and 2K full-replay speedups failed the mean-loss check against BF16. The short-context trainer preset keeps its previous settings.

The RTX preset test checked its 8K and 16K flags against the actual launch configurations. The GPU kernel and SFT smoke tests passed. A GPT-OSS router-gradient convention test failed in the same shard on the incoming branch and on the Blackwell branch, and passed in isolation.

The trial table includes failed launches. The trainer table includes every candidate and the paired stock result. The evidence archive holds per-step measurements, source patches, job IDs and launch logs. Completed GPU jobs exited after their last case under a 20-minute active cap. A duplicate verification job was canceled during startup. These are development measurements. The competition batch-size sweep and final submission are separate.

[Trials](trials.csv) · [Trainer measurements](trainer.csv) · [Evidence archive](evidence.tar.gz)
