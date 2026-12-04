# Profiling packed LFM3 SFT on a single RTX PRO 6000

## Corrected training results

The corrected NVFP4 recipe reached 35,780 tokens/s at 8K, 38,198 at 16K and 39,733 at 32K. Each value is the median of three unprofiled launches on the same card as its control. The throughput gains over the previous NVFP4 recipe were 11.5%, 14.5% and 14.5%. All three points passed the reference checks. Both LFM3 GPU test suites passed. At 32K the full step fell from 941.0 to 819.6 ms. [Training results](benchmark.csv) · [Profile comparison](profile-comparison.csv) · [16K and 32K recordings, GPU tests and Chrome traces](qualified-long-records.tar.gz)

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
