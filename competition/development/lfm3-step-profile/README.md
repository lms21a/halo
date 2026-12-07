# Profiling packed LFM3 SFT on a single RTX PRO 6000

The [MLP follow-up](mlp/) compares the next gate projection and gradient-packing kernels with the recipe below, including multi-row training.

## Corrected training results

These medians cover three ten-update Halo launches per configuration on one Hugging Face RTX PRO 6000 Blackwell Server Edition. The job image was `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`. Steps six through ten supply the steady-state rate. At each target length the job discarded a warmup on every side and rotated the order of stock Halo, the previous NVFP4 recipe and the corrected recipe across repeats. Every fitting pair passed the reference loss and input checks and matched the packed layouts and optimizer updates. At 16K and 32K stock exhausted memory, so the numerical control at those lengths is the previous NVFP4 recipe.

| Context | Previous NVFP4 tokens/s | Corrected tokens/s | Gain | Corrected peak | Profiled step, previous to corrected |
|---:|---:|---:|---:|---:|---:|
| 8,192 | 32,095 | 35,780 | 11.5% | 22.10 GiB | 254.8 to 229.9 ms |
| 16,384 | 33,373 | 38,198 | 14.5% | 32.81 GiB | 486.3 to 426.1 ms |
| 32,768 | 34,701 | 39,733 | 14.5% | 54.23 GiB | 941.0 to 819.6 ms |

At 32K the corrected step spent 307.7 ms in the MLP, 87.3 ms in the vocabulary projection and loss, and 73.0 ms in normalization. The corresponding previous times were 323.0, 133.1 and 123.1 ms. The MLP remains the largest named component. Its native NVFP4 matrix multiplies took 97.5 ms and the paired forward gate and up projections took 80.1 ms. The profiles were separate launches from the timed repeats. [Profile comparison](profile-comparison.csv) · [16K and 32K recordings, GPU tests and Chrome traces](qualified-long-records.tar.gz)

The earlier arithmetic ceiling estimate was about 171,000 tokens/s at 8K and 162,000 at 16K and 32K for these packed rows. It assumes every linear layer uses NVFP4 in both directions and attention runs in BF16. The corrected mixed-precision rates reach approximately 20.9%, 23.6% and 24.5% of those estimates. [NVIDIA server specifications](https://www.nvidia.com/en-us/data-center/rtx-pro-6000-blackwell-server-edition/) · [Dense Tensor Core rates in Appendix A](https://www.nvidia.com/content/dam/en-zz/Solutions/design-visualization/quadro-product-literature/NVIDIA-RTX-Blackwell-PRO-GPU-Architecture-v1.0.pdf#page=45)

The complete sweep covered eleven distinct shapes, including batch one, the [largest stock-fitting batches](../lfm3-nvfp4/base-capacity.json) and the long-context extension. The scoring function gave a 1.986× geometric mean over the 7 paired stock points. At 64K the existing checkpointed preset reached 31,163 tokens/s and 66.12 GiB. At 128K both sides exhausted memory. [Full matrix](benchmark.csv) · [Batch-one launches](qualified-short-records.tar.gz) · [4K and 2K maximum batches](qualified-maxa-records.tar.gz) · [1K maximum batch and 64K](qualified-maxb-records.tar.gz) · [128K capacity](qualified-limit-records.tar.gz)

Hugging Face billed 148 GPU minutes and 20 CPU minutes for this round, USD 7.32 total. The GPU jobs ran serially. The first 1K wrapper passed the default BF16 mode as an explicit learner option and stopped during setup. The corrected wrapper reproduced Halo's ordinary BF16 invocation, and the fresh job supplied the reported repeats. Both LFM3 GPU suites and the focused CPU tests passed. The GPT-OSS routing convention test failed on the same CPU flavor on both the parent and the corrected checkout. [Verification logs and billing](verification.tar.gz)

## Profiling the previous recipe

The MLP was the largest component at each measured length. These traces cover step six of ten in the ordinary Halo trainer running the [NVFP4 backward experiment](../lfm3-nvfp4/). Each launch started from the same pinned release and used batch one, the packed FineWeb-Edu rows, FlexAttention and fused PyTorch AdamW. The losses and input and layout digests matched the earlier NVFP4 runs. The trace includes the optimizer and the wait for the next batch.

| Context | Profiled step | GPU busy | MLP | Vocabulary projection and loss | Normalization | FlexAttention | Optimizer |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 254.8 ms | 236.7 ms | 88.1 ms | 38.3 ms | 17.1 ms | 12.6 ms | 16.7 ms |
| 16,384 | 486.3 ms | 464.4 ms | 165.4 ms | 71.0 ms | 51.6 ms | 40.1 ms | 16.7 ms |
| 32,768 | 941.0 ms | 910.8 ms | 323.0 ms | 133.1 ms | 123.1 ms | 84.0 ms | 16.7 ms |

GPU busy time counts overlapping activity once. Module times add kernel durations attributed through the host operation that launched each kernel. The CSV includes gated convolution and the remaining kernels. Attention and convolution linear projections issued as ordinary matrix multiplies fall in the remaining group. Use unprofiled runs for throughput comparisons since exporting a trace perturbs the surrounding steps.

[Timing breakdown](step-profile.csv) · [Chrome traces, kernel tables, attribution script and job ID](step-traces.tar)

## Which changes paid off at 8K

The MLP derivative kernel reads the saved gate activations and writes the operands for three backward matrix products. On the release shape, visiting 16-token tiles with four warps and mapping adjacent programs to hidden columns reduced that kernel from 0.575 to 0.454 ms per layer. The packed bytes and block scales matched the previous kernel. A variant that normalized through FP16 changed output bytes and was discarded. The existing 64-token forward tile was fastest among the 18 tested forward settings.

In separate ten-update training runs, tuning the MLP packer reached 32,065 tokens/s against controls at 31,277 and 31,381. Moving a fourth MLP backward product to NVFP4 on top of that reached 32,008. The larger saving came from the vocabulary projection. FP8 logits with an NVFP4 weight gradient reached 33,142 tokens/s on their own. Keeping the logits in BF16 reached 32,504. The combined recipe also packs convolution projection weight gradients and fuses the release RMSNorm reduction. It keeps fused PyTorch AdamW and updates all model parameters.

Two combined screens reached 36,379 and 36,389 tokens/s against same-job controls of 32,186 and 32,187. Stock-relative mean loss differed by 0.338% and the point passed the per-step band. Computing the forward partial sums directly in FP32 ran once at 36,620. We kept the replicated version with the existing forward arithmetic. [All short screens](short-tests.csv) · [Kernel trials, job sources and per-step recordings](short-tests.tar.gz)

The three-repeat 8K prototype comparison measured 9,721 tokens/s for stock Halo, 32,114 for the previous NVFP4 recipe and 35,845 for the combined kernels. Peak allocation rose from 19.89 to 20.60 GiB relative to the previous recipe. Stock and both NVFP4 variants took the same optimizer updates on the same token layouts. All paired checks passed. A separate trace put the step at 229.0 ms, with 85.1 ms in the MLP and 24.1 ms in the vocabulary projection and loss. [Prototype comparison, logs and trace](formal8-records.tar.gz)

## Gradient checks and the retained gates

The first candidate passed the ten-step loss checks but failed the independent GPU kernel test. Its largest MLP gradient error was 23.0% of the BF16 reference tensor's peak, above the 18% limit. Combining INT4 saved gates with NVFP4 backward multiplication lost more precision than either change alone. NVFP4 convolution weight gradients also exceeded the 12% projection bound. A separate byte test found that the compensated division lost the sign of negative zero.

The corrected kernel preserves signed zero and saves the forward gate and up projections in E4M3. It uses native NVFP4 for the MLP input and weight gradients, and FP8 for convolution gradients. It passed both original gradient bounds, the signed-byte and scale oracle, the RMSNorm comparison and the vocabulary loss and gradient checks. The largest measured MLP error fell to 17.2%. Saving the gates in BF16 also ran, but one down-projection gradient still exceeded the bound. Keeping the entire MLP backward in FP8 passed the tests at 34,318 tokens/s. The E4M3-gate version reached 35,656 in the same short screen. [Corrected screens](corrected-screens.csv) · [GPU tests and the canceled rerun](correction-trials.tar.gz) · [First 16K and 32K comparisons](first-16k-32k.tar.gz)

## Reproduce one corrected comparison

Run this command on one RTX PRO 6000 in the public Blackwell Halo image. It starts each launch from the pinned model. It compares stock Halo, the prior NVFP4 recipe and the corrected kernels in temporary checkouts. The same command accepts 16384 and 32768. Add `--profile` to record a separate training step after the timed repeats.

```bash
python competition/development/lfm3-step-profile/replay.py --seq 8192 --out /scratch/lfm3-nvfp4-8k
```

The clean 8K replay reached 35,780 tokens/s, compared with 32,095 for the previous NVFP4 recipe and 9,726 for stock. All paired checks passed. [Replay source](replay.py) · [Pinned patches and profiling routines](experiment.tar.gz) · [8K trainer logs, checks and trace](qualified8-records.tar.gz)

The next round timed trainer startup, isolated the remaining projection kernels and compared paired updates against separate trainer launches. [Iteration timings and commands](iteration/)
