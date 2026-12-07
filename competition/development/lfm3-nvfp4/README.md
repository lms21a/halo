# NVFP4 on the RTX PRO 6000

On a single RTX PRO 6000 Blackwell Server Edition, native NVFP4 matrix multiplication reached 969–1,164 dense TFLOP/s on five LFM3 MLP shapes. FP8 reached 696–789 and BF16 reached 363–397. The timer covered twelve cuBLAS products after three warmups. Both operands were packed before timing. Each product of two all-ones matrices returned the reduction length.

At 8,192 tokens and batch one, changing both SwiGLU input projections to NVFP4 raised mean training loss by 1.46% against BF16. Changing just the gate raised it by 0.71%, and changing just the up projection raised it by 1.06%. Each exceeded the 0.5% mean-loss floor. The incumbent E4M3 path was 0.39% above BF16 on the same rows. These are single-run development screens.

The backward experiments keep the forward projections at their incumbent precision. They pack 16 values per E4M3 scale, with two E2M1 values per byte. The MLP derivative kernel can produce packed operands directly for the input gradient and the gate, up and down weight gradients. The vocabulary kernel can also pack its weight-gradient operand. All model parameters receive training updates.

## NVFP4 in the Halo trainer

In the same one-GPU job, stock Halo reached 9,761 tokens/s, the FlexAttention preset reached 31,415, and the preset with NVFP4 backward reached 32,050. These are medians of three launches per configuration. NVFP4 added 2.02% over the preset and lowered peak allocation from 20.06 to 19.89 GiB. Both comparisons passed the token, layout, parameter-update and loss checks. An independent replay from a fresh clone reached 31,911 tokens/s against 9,597 for stock, with the same 19.89 GiB peak. It took 322 seconds including setup. A separate FlashAttention 2 run reached 31,803 tokens/s but changed the recorded layout and failed the comparison.

At 16K and 32K we also compared the FlexAttention trainer with FP8 and NVFP4 backward in the same job. Each side used the exact training recipe and packed rows from the corresponding standard grid point. All three context lengths updated 286 parameter tensors per step, passed the paired checks and cleared the timing noise band. The 16K and 32K launches alternated order across repeats. At 8K the three extra NVFP4 repeats followed the stock and FP8 comparison.

| Context | Flex + FP8 tokens/s | Flex + NVFP4 tokens/s | Gain | NVFP4 peak GiB |
|---:|---:|---:|---:|---:|
| 8,192 | 31,415 | 32,050 | 2.02% | 19.89 |
| 16,384 | 32,307 | 33,326 | 3.16% | 29.62 |
| 32,768 | 33,636 | 34,695 | 3.15% | 49.08 |

To repeat the 8K NVFP4 experiment in the public Blackwell Halo image, run the following from the root of the private checkout. The command applies the measured source patch in a temporary clone and runs the ordinary Halo SFT comparison against the competition base. Supply a new results directory on scratch.

```bash
python competition/development/lfm3-nvfp4/replay.py --out /scratch/lfm3-nvfp4-8k
```

The first packer rounded some halfway values to the adjacent FP4 code during division by the block scale. Exact division passed the byte and scale tests but slowed training. The measured patch computes a reciprocal estimate, recovers its remainder with a fused multiply-add, and corrects the quotient before converting to E2M1. The corrected packer matched all 163,840 reference bytes and both scale arrays. The global shifts for the MLP gradients and projection weights were calibrated on this checkpoint and training recipe. [cuBLAS block-scale layout](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout)

## Halo trainer sweep

The clean RTX preset and the competition base ran on the same card in the same job at each point. Each launch started from the pinned weights. The comparison discarded a warmup on each side, alternated launch order across three repeats, and timed steps 6–10 of ten updates. The normal trainer used fused PyTorch AdamW on both sides. Check [the base batch probes](base-capacity.json) for the stock memory boundary at each standard length.

The preset passed at every standard point the two revisions fit. The reference scoring function gave a 1.947× geometric mean across those seven points, with all seven outside the noise band. At 16K and 32K, only the preset completed, so both capacities are reported without a stock speedup. The longest standard comparison took 607 seconds, including a 301-second first update at 4K × batch 3.

| Context | Batch | Stock tokens/s | RTX preset tokens/s | Preset peak GiB | Paired checks |
|---:|---:|---:|---:|---:|---|
| 1,024 | 1 | 10,010 | 10,593 | 14.18 | passed |
| 1,024 | 14 | 7,317 | 20,879 | 42.17 | passed |
| 2,048 | 1 | 12,431 | 14,778 | 14.94 | passed |
| 2,048 | 7 | 7,314 | 20,731 | 42.17 | passed |
| 4,096 | 1 | 11,827 | 14,364 | 19.88 | passed |
| 4,096 | 3 | 7,867 | 20,949 | 37.74 | passed |
| 8,192 | 1 | 9,761 | 31,415 | 20.06 | passed |
| 16,384 | 1 | OOM | 32,285 | 29.95 | stock OOM |
| 32,768 | 1 | OOM | 33,557 | 49.73 | stock OOM |
| 65,536 | 1 | OOM | 31,288 | 66.12 | stock OOM |
| 131,072 | 1 | OOM | OOM | — | both OOM |

The initial compact 64K preset exhausted memory allocating the next MLP product. Packing the saved gates, fusing RMSNorm and recomputing attention and eight convolution layers brought peak allocation to 66.12 GiB. Each of the three launches finished all ten steps. At 128K both stock and the tested compact preset exhausted memory in every launch. A speedup and paired numerical equivalence require a stock run to finish.

For 64K and 128K the base preprocessing command packs 4,096 source documents. The original 128K attempt stopped before timing because a packing group ended in a partial row. Commit `926821b3` selects the first ten full rows in source order for both revisions and records their indices. On the observed 128K sample it skips only row index seven. The training code is identical to the standard sweep. The final preset at `186b40b3` selects the measured flags and sample size through the normal CLI. The initial 64K failure is retained in [the full matrix](matrix.csv).

In the exact-division packer profile at 8K, the GPU spent 47 ms out of 246 ms on gate derivatives and packing and 30 ms on NVFP4 matrix multiplies. Attention took another 34 ms. These times describe the slower packer. They explain why the isolated matrix multiply rate alone gives a poor estimate of training speed.

## Kernel screens and records

The separate kernel-development replay uses ten updates of the pinned LFM3-1.7B release on FineWeb-Edu, with packing seed 42. Rates use synchronized steps 6–10. Mean-loss differences use steps 2–10. The BF16 control uses fused PyTorch AdamW. Its optimized control uses E4M3 MLP products, INT4 saved gates, a tiled vocabulary loss and eight-bit AdamW. A fresh process loads the original weights for every measurement.

The image is `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` with PyTorch 2.11.0+cu130. The early screening workers used `b63cfa7c1cf6a5dd3c811989087acddcae90d359`. The normal Halo trainer sweep used `deb7c224035affbf0077b7390f745fb3dd4c561e` against stock `2e91de0e3aab1387d608845ecc3ec119c7924775`. The Hugging Face GPU jobs ran serially. A first backward-kernel job stopped at warmup after Triton rejected a redundant alignment hint on a compile-time constant. Hugging Face billed 140 GPU minutes ($6.41662) and 18 CPU minutes ($0.444006) for this round. Both LFM3 GPU test suites and all 27 final focused CPU tests passed. The existing GPT-OSS routing test failed in the broader convention runs and passed when run alone.

[NVFP4 trainer comparisons](nvfp4-trainer.csv) · [Full trainer results and startup times](matrix.csv) · [Matrix timings](gemm.csv) · [Training trials](trials.csv) · [Paired analysis](analysis.json) · [Source patches, job commands, GPU logs and per-step measurements](evidence.tar.gz) · [64K and 128K trainer logs](long-context.tar.gz) · [Reference scoring output](grid-summary.json)
