# Profiling packed LFM3 SFT on a single RTX PRO 6000

The MLP was the largest component at each measured length. These traces cover step six of ten in the ordinary Halo trainer running the [NVFP4 backward experiment](../lfm3-nvfp4/). Each launch started from the same pinned release and used batch one, the packed FineWeb-Edu rows, FlexAttention and fused PyTorch AdamW. The losses and input and layout digests matched the earlier NVFP4 runs. The trace includes the optimizer and the wait for the next batch.

| Context | Profiled step | GPU busy | MLP | Vocabulary projection and loss | Normalization | FlexAttention | Optimizer |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 8,192 | 254.8 ms | 236.7 ms | 88.1 ms | 38.3 ms | 17.1 ms | 12.6 ms | 16.7 ms |
| 16,384 | 486.3 ms | 464.4 ms | 165.4 ms | 71.0 ms | 51.6 ms | 40.1 ms | 16.7 ms |
| 32,768 | 941.0 ms | 910.8 ms | 323.0 ms | 133.1 ms | 123.1 ms | 84.0 ms | 16.7 ms |

GPU busy time counts overlapping activity once. Module times add kernel durations attributed through the host operation that launched each kernel. The CSV includes gated convolution and the remaining kernels. Attention and convolution linear projections issued as ordinary matrix multiplies fall in the remaining group. Use unprofiled runs for throughput comparisons since exporting a trace perturbs the surrounding steps.

[Timing breakdown](step-profile.csv) · [Chrome traces, kernel tables, attribution script and job ID](step-traces.tar)
