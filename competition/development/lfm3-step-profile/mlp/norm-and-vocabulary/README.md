# Normalization, MLP gradients and vocabulary loss on SM120

These jobs train LiquidAI/LFM3-1.7B on one RTX PRO 6000 with the Blackwell 1.3.0 Halo image. The control is the 128 MiB cuBLASLt workspace preset at `1f1bfd1b`. The trainer makes ten optimizer updates on the same packed FineWeb-Edu rows and times updates six through ten.

## RMSNorm backward

At 32K the full-step trace attributed 6.97 ms to clearing 119 RMSNorm input-gradient buffers. The installed Liger backward kernels write every valid element. A separate allocation preserves the incoming gradient where residual branches share it. With the same number of calls as the trace, the median kernel times sum to 41.12 ms with the original allocation, 33.91 ms with an uninitialized allocation, and 32.40 ms with the uninitialized allocation and four-row hidden-state tiles. The query and key kernels used sixteen rows per tile. The test prefilled the destination with NaNs. The kernel overwrote every element, and input and weight gradients matched Liger exactly on all five tested shapes, including two partial tiles. The 48 residual gradient additions, which took 12.14 ms in the trace, remained separate. [Kernel timings and numerical checks](norm-kernels.csv)

## MLP backward

With three launches per side, pinning the cuBLASLt algorithms and folding the output scales into the matrix products raised 16K throughput from 41,121 to 41,596 tokens/s (+1.16%). At 32K it rose from 43,075 to 43,438 (+0.84%), within the benchmark's 1% noise band. The ten recorded losses matched exactly at 16K. All loss checks passed at 32K. [Training launches](trainer-screens.csv) · [Job inputs, kernel results and trainer logs](kernel-and-mlp-runs.tar.gz)

## Vocabulary loss

The head processed all 128,000 classes at 32K. Chunks of 1,024, 2,048 and 4,096 tokens took 78.49, 76.27 and 75.46 ms respectively. The largest chunk used 0.74 GiB more peak GPU allocation than the smallest. The FP8 activation scale covers a chunk, so changing the chunk boundary can change rounding. The three synthetic masked-label cases differed from the FP32 reference loss by less than 0.001, and every ignored token had zero input gradient. [Timings, memory and numerical errors](vocabulary-kernels.csv)

In separate 32K trainer launches, 1,024-token controls reached 43,166 and 43,198 tokens/s. Changing only the chunk to 2,048 reached 43,298, and 4,096 reached 43,363. Changing only the RMSNorm allocation reached 43,683, and using the four-row hidden-state tile reached 43,682. Fusing only the MLP output scales through PyTorch reached 43,487. [All launch records and logs](32k-trainer-runs.tar.gz)


With the RMSNorm and vocabulary changes together at 16K, three rotated launches per variant gave 41,825 tokens/s for the two changes alone, 42,112 with PyTorch applying the MLP scales in the matrix epilogue, and 42,266 with explicit cuBLASLt algorithms. The explicit choice gained 1.05% against the first variant and 0.36% against the PyTorch variant. The PyTorch variant gained 0.69% against the first variant, within the noise band. All ten losses matched across the three variants. The preset uses the PyTorch operation, which avoids three output rescaling passes and leaves kernel selection to the installed CUDA library. [Rotated trainer launches and source](16k-combined-trials.tar.gz)

At 32K, the profiled optimizer step dropped from 751.89 to 736.55 ms. All 119 RMSNorm input-gradient clears disappeared. Normalization dropped from 73.05 to 63.12 ms, vocabulary projection and loss from 75.03 to 71.34 ms, and the MLP from 255.47 to 251.13 ms. All 48 residual gradient accumulations remained. [Paired full-step profiles](profiles.csv)
