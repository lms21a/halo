# LFM3 MLP on RTX PRO 6000 Blackwell

## Training with the larger cuBLASLt workspace

The single-row NVFP4 recipe gives PyTorch 128 MiB of scratch per CUDA stream to select cuBLASLt algorithms. Each throughput is the median of three fresh, ten-update launches on one RTX PRO 6000 Blackwell, with identical data, token and layout digests, and all 286 parameter updates. The timed region covers updates six through ten. The profiles came from separate paired trainer launches. [Results for all eleven shapes](workspace-benchmark.csv) · [Full-step profiles](workspace-profiles.csv)

| Context, batch one | Previous tokens/s | New tokens/s | Gain | MLP ms | Full step ms |
|---|---:|---:|---:|---:|---:|
| 8K | 37,034 | 38,389 | +3.66% | 79.0 → 74.7 | 224.0 → 216.3 |
| 16K | 39,641 | 41,019 | +3.47% | 141.6 → 135.4 | 409.0 → 395.0 |
| 32K | 41,274 | 43,097 | +4.42% | 277.5 → 257.3 | 788.6 → 754.4 |

At 8K, stock Halo reached 9,688 tokens/s under its usual workspace and 9,646 with the enlarged workspace. Stock exceeded GPU memory at 16K and 32K. The reference timing verdict put all three improvements over the previous preset outside noise. At 32K, the three native NVFP4 MLP backward products together took 97.4 ms before and 79.7 ms after the change. [8K stock and learner controls](proof8-records.tar.gz) · [16K and 32K traces](prooflong-records.tar.gz)

The full sweep scored 2.108× over stock across the 7 shapes both could run. The checkpointed 64K preset reached 31,281 tokens/s. Both arms exhausted memory at 128K. [Small contexts](proofshort-records.tar.gz) · [4K and 2K maximum stock-fitting batches](proofma-records.tar.gz) · [1K maximum batch and 64K](proofmb-records.tar.gz) · [128K capacity](proofcap-records.tar.gz)

Both GPU suites, in-image Ruff and all 36 focused CPU tests passed. The GPT-OSS routing convention test reproduced its earlier failure on the CPU runner. Hugging Face billed 107 GPU minutes and 18 CPU minutes (USD 5.22) for this algorithm search, its training screens and its full sweep. [Test output, source hashes and billing](workspace-verification.tar.gz)

## MLP packing results

The new MLP ran against commit `1a07bc43` and stock Halo on the same GPU. Each arm started from the pinned LFM3-1.7B checkpoint. The comparison discarded one warmup and rotated the order of three ten-update launches. Steps six through ten supplied the steady-state rate. Every fitting pair passed the reference loss checks and used the same token IDs, document layouts and optimizer updates.

| Context × batch | Previous tokens/s | New tokens/s | Raw gain | Reference timing verdict | Peak GiB |
|---|---:|---:|---:|---|---:|
| 1,024 × 14 | 20,849 | 23,480 | +12.62% | outside noise | 41.73 |
| 2,048 × 7 | 20,671 | 23,233 | +12.39% | outside noise | 41.73 |
| 4,096 × 3 | 20,949 | 23,252 | +11.00% | outside noise | 37.36 |
| 8,192 × 1 | 35,850 | 37,102 | +3.49% | outside noise | 22.10 |
| 16,384 × 1 | 38,190 | 39,666 | +3.86% | outside noise | 32.81 |
| 32,768 × 1 | 39,692 | 41,157 | +3.69% | outside noise | 54.23 |

At 32K the MLP fell from 308.3 to 277.3 ms and the full step from 819.4 to 788.2 ms. At 2K × 7 the MLP took 205.1 ms with the previous preset and 126.8 ms with the MLP-only NVFP4 mode. The traces came from separate launches of both arms on the same card. [Full-step timings](step-profiles.csv) · [8K records](target8-records.tar.gz) · [16K and 32K records](targets-long-records.tar.gz)

Across eleven distinct shapes, the geometric mean of the reference-scored speedups was 2.092× over the 7 shapes where stock and the preset both fit. At 64K the checkpointed recipe reached 31,162 tokens/s. Neither arm fit at 128K. The 16K and 32K speed comparisons use the previous working preset because stock exhausted memory. [All measurements](benchmark.csv) · [Short contexts](short-records.tar.gz) · [4K and 2K maximum batches](batch-a-records.tar.gz) · [1K maximum batch and 64K](batch-b-records.tar.gz) · [128K capacity](capacity-records.tar.gz)

Hugging Face billed 120 GPU minutes and 5 CPU minutes, USD 5.66. Both GPU suites and all 32 focused CPU tests passed. The GPT-OSS routing convention test failed again on the same CPU flavor that reproduced it on the previous checkout. [Earlier CPU control](../verification.tar.gz) · [Verification records and billing](verification.tar.gz)

## Reproduction

From the checkout in the public Blackwell 1.3.0 Halo image, run the command below on one RTX PRO 6000. It compares the current preset against stock at the requested point. Use `--seq 2048 --batch 7` for the MLP-only multi-row preset. The job archives also include the three-arm driver, its exact source patches and each launch record.

```bash
python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 8192 --batch 1 --out /scratch/lfm3-mlp-8k
```

## Short experiments

The comparison starts at private commit `1a07bc43`, where the 32K packed training step spent 307.7 ms in the MLP. The jobs used one RTX PRO 6000 and the public Blackwell 1.3.0 Halo image. The MLP forward reads both gate weights, multiplies by the same quantized input and saves the resulting gate activations. Its backward produces the row-major input gradient and two transposed weight-gradient operands. [Previous full-step profiles](../profile-comparison.csv)

At 32K, accumulating gate and up directly in FP32 with 128 tokens and 64 output columns per program reduced one layer's projection from 3.63 to 2.93 ms. Concatenating the weights for cuBLAS took 4.01 ms including packing, compared with 3.51 ms for the existing fused kernel including its packs. Interleaving the weights before the timed kernel produced a similar result to direct accumulation and required another weight layout. At 8K, changing the derivative tile from 16 × 128 to 32 × 64 and rounding through FP16 reduced the pack from 0.483 to 0.334 ms. All packed bytes and all block scales matched on these BF16 inputs. Multiplying by a reciprocal without the rounding step changed bytes.

Fusing the FP8 backward matrix product into the derivative pack ran slower than launching them separately at both lengths. Reversing the NVFP4 matrix operands and restoring the output layout also ran slower. Moving the global scale into the NVFP4 matrix product produced the same BF16 result for the three backward shapes at both lengths. [All kernel timings](kernel-trials.csv) · [GPU job inputs and outputs](kernel-records.tar.gz)

At 8K, the MLP with a shared activation read for FP8 and transposed NVFP4 packing reached 36,792 tokens/s in one ten-update run. The preceding and following controls reached 35,583 and 35,789. An NVFP4 down projection reached 37,015 but its mean loss from step two was 1.03% above stock. An NVFP4 gate/up forward failed the 16% peak-error bound and an NVFP4 gradient into the SwiGLU activation failed the 18% gradient bound. Both stopped before the training screen. [All full-step screens and controls](8k-screens.csv) · [Trainer and precision-test records](8k-screens.tar.gz)

The 32K screen also compared the fused global NVFP4 scale with the simpler mixed pack. The difference between those candidates was below one percent, so the full sweep used the simpler pack. [32K and multi-row screens](additional-screens.csv) · [Short trainer logs](additional-screens.tar.gz)

## cuBLASLt and MLP packing experiments

We measured 1,224 cuBLASLt configurations across the five largest MLP products at 8K, 16K and 32K. At 32K, the three native NVFP4 backward products took 1.77, 1.67 and 0.90 ms per layer through the existing PyTorch path. The fastest configurations took 1.30, 1.43 and 0.70 ms. These measurements include the output rescaling. The 32 Triton gate/up variants using tensor memory descriptors produced identical output and showed no consistent advantage in the interleaved timings. [Matrix products](matmul-algorithms.csv) · [Gate/up timings](gate-tma.csv)

Two 8K variants preserved every recorded training loss. Packing both down-weight layouts together reached 36,483 tokens/s and using the paired FP16-to-E2M1 conversion reached 36,462. The controls reached 36,428 and 36,434. Directly packing the BF16 SwiGLU product for a native NVFP4 down projection failed the independent forward error bound, including with a 16-point Hadamard rotation on both operands.

Giving PyTorch a separate 128 MiB cuBLASLt workspace reached 38,937, 40,890 and 43,107 tokens/s in the 8K, 16K and 32K screens. Forcing the three backward products to a single cuBLASLt configuration reached 38,423 and 42,602 at 8K and 32K, with identical losses to the controls. Combining both changes in one 16K run reached 41,391. Reducing the workspace to 32 MiB reached 40,660 at that length. These are single ten-update screens. [Training comparisons](follow-up-trainer.csv) · [Source, job records and numerical checks](algorithm-experiments.tar.gz)

The follow-up tests measured RMSNorm gradient writes, vocabulary loss chunk sizes and the three MLP backward products on the 128 MiB workspace preset. [Measurements and trainer logs](norm-and-vocabulary/)
