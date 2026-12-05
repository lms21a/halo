# Joined attention projections and residual gradients on RTX PRO 6000

The single-GPU LFM3-1.7B preset at `abafa456` reached 44,984 tokens/s at 32K, up 1.91% from the previous preset. It joins the attention projections, normalizes queries and keys from the joined tensor, and accumulates the residual gradient inside RMSNorm backward. Value and output-gate tensors stay compact. The added peak allocation was 0.13 GiB at each of the three target lengths.

| Packed tokens, batch one | Previous tokens/s | New tokens/s | Change | Peak GiB |
| ---: | ---: | ---: | ---: | ---: |
| 8,192 | 39,372 | 39,655 | +0.72% (within noise) | 23.21 |
| 16,384 | 42,127 | 42,650 | +1.24% | 33.92 |
| 32,768 | 44,139 | 44,984 | +1.91% | 55.34 |

Each point used the same GPU for stock Halo, the previous preset and the combined change, with a warm-up and three measured launches per side. Steady throughput covers the final five of ten optimizer updates. All 286 parameters updated. The packed token and layout hashes matched. All applicable reference loss checks passed. Stock Halo reached 9,563 tokens/s at 8K and ran out of memory at 16K and 32K. [Qualification records](qualification.csv) · [Target-context jobs, logs and traces](target-contexts.tar.xz)

The 32K profiled step fell from 736.82 to 723.27 ms. The previous step launched 81 separate kernels for hidden-state gradient additions under autograd. The new trace had none in that category and showed 48 fused residual RMSNorm backward calls. The number of CUDA kernels in the step fell from 2,687 to 2,540. [Profiled steps](profiles.csv) · [Kernel counts and time](kernel-counts.csv)

Run one point from a clean checkout in the Blackwell Halo image on one RTX PRO 6000. Use a new directory on scratch for the output.

```bash
python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 32768 --batch 1 --out /scratch/lfm3-residual-32k
```

## Isolated trials

The 32K control trained LiquidAI/LFM3-1.7B at 44,156 tokens/s on one RTX PRO 6000. Joining the four BF16 attention projections and leaving their outputs as views reached 44,582 tokens/s. The medians cover three ten-update launches per side on the same packed FineWeb-Edu rows, with updates six through ten timed. The 0.96% difference fell inside the reference judge's 1% noise band. Peak allocation rose from 55.21 to 57.07 GiB. All five training checks passed and all 286 parameters updated at every step.

At 32K the projection, query/key normalization and gate sigmoid took 5.19 ms per layer with separate projections and 4.52 ms with joined views, including backward. A second screen measured 4.56 ms with the views and 4.45 ms when RMSNorm read the strided query and key directly and also saved a compact copy for backward. The two normalization paths gave identical outputs and gradients at 8K, 16K and 32K. Each layout screen tested all three contexts in 14 seconds inside the container. [Individual median kernel times](kernels.csv)

Seven changes to the FP8 conversion tile used by the convolution projections also preserved all tested outputs and gradients. At 32K the best single tile across the input and output projections saved 0.009 ms per pair. There are 13 such pairs per step. The baseline 32 × 128 tile remains a reasonable choice across the tested shapes.

The 32K trace recorded 48 residual gradient additions. Applying the addition inside the hidden-state RMSNorm backward kernel reduced one call from 0.557 to 0.380 ms. The 8K and 16K times fell from 0.109 to 0.062 ms and from 0.283 to 0.199 ms. The control used Halo's packed RMSNorm followed by a BF16 residual addition. The fused version used the affine gradient equations from Liger Kernel 0.8.4 and rounded the input gradient to BF16 before adding the residual. All three shapes produced bit-identical input and weight gradients.

The first ten-update launch in the combined 32K screen took 59.75 seconds to finish the first update. The following eight launches took a median 24.61 seconds to reach the same point, while their five measured updates took 3.68 seconds. Running multiple candidates with the same prepared data and compiler caches kept that cold start to one launch per job.

## Grid and job costs

Ten of the eleven points fit the optimized preset. At 64K it reached 31,278 tokens/s with 66.12 GiB peak allocation. Both sides exhausted memory at 128K on every repeat. The measured largest-batch points used 14 rows at 1K, seven at 2K and three at 4K. [All points and fit outcomes](qualification.csv) · [Short, large-batch and capacity job logs](remaining-contexts.tar.xz)

On the cold 4K × 3 launch the first optimizer update took 316.93 seconds. In the first measured repeat on that worker it took 4.02 seconds, and the entire five-update timing window took 2.62 seconds. In the 32K development screen the residual change alone gained 0.95%, within noise. The residual and attention changes together gained 2.35%. Their independent 32K qualification is in the table above. [Every development trainer launch](trainer.csv) · [Screen inputs, output records, test logs and billing](experiments.tar.gz)

The final GPU kernel and SFT trainer/export tests passed. Ruff and all 37 focused CPU tests passed. The CPU convention suite reproduced the GPT-OSS routing cosine failure on both the unmodified competition base and the final candidate. An earlier check flagged two instance binding names. The corrected source passed that convention. One GPU validation job stopped early to switch to the corrected source. The round used 107 GPU minutes and 15 CPU minutes for $5.38, including that job. Each GPU job used one RTX PRO 6000.
