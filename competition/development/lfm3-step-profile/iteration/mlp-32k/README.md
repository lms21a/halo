# Gate and up projections in the 32K LFM3 MLP

The 32K profile at `df88265b` attributed 256.50 ms of a 723.27 ms training step to the 24 decoder MLPs. Forward used 102.76 ms and backward used 153.74 ms. The table sums CUDA kernel, copy and memset durations by their parent autograd operation. Each of the seven named operations ran once per layer. [Kernel times, call counts and operand shapes](mlp-trace.csv)

| Operation | GPU ms per step |
| --- | ---: |
| FP8 gate and up projections with SwiGLU | 64.59 |
| SwiGLU derivatives and gradient packing | 33.20 |
| NVFP4 gate and up weight gradients | 33.17 |
| FP8 gradient into the gated activation | 32.22 |
| FP8 down projection | 29.94 |
| NVFP4 gradient into the MLP input | 29.52 |
| NVFP4 down-projection weight gradient | 16.88 |
| Other scaling, packing, transposes and copies | 16.98 |

The candidate packs 64 gate rows followed by 64 up rows, preserving each weight's FP8 scale. One tiled matrix product computes both outputs. The kernel rounds each projection to BF16, computes SwiGLU and writes its product and saved gates with the Tensor Memory Accelerator. The backward kernel processes 64 tokens by 32 columns per tile, using the same NVFP4 representation as the previous preset.

## Short screens

One layer at the 32K training shape took 3.030 ms for both weight packs and the original gate/up projection. The joined projection and stores took 2.881 ms with the same output bytes. The 30 output-store configurations took 22.4 seconds together on the worker. A K-major weight layout took 3.096 ms against a 2.971 ms control. Retiling the backward kernel took 1.186 ms against 1.285 ms and reproduced all six packed outputs byte for byte. The 40 backward configurations took 45.5 seconds together. An alternative absolute-maximum reduction saved less than 0.002 ms per call on each input shape. The first joined-projection launch stopped at compilation because the requested accumulation interval exceeded the reduction tile. [All measured kernel variants](screens.csv)

Native NVFP4 gate/up forward took 2.977 ms, or 3.019 ms with a 16-wide Hadamard transform, against a 3.245 ms FP8 control. These timings include packing the input. Both variants exceeded the existing BF16 forward-error bound. Only the byte-preserving FP8 candidate advanced to training.

On a single RTX PRO 6000 at 32K, two independent ten-update controls reached 45,131 and 45,155 tokens/s around a 45,597 tokens/s candidate launch. All ten losses matched. This 1.01% preview gain triggered the repeated comparisons below. [Preview trainer records](trainer.csv)

## Repeated trainer comparisons

Each side used one warm-up and three timed ten-update launches of LiquidAI/LFM3-1.7B on the same RTX PRO 6000, with the same packed FineWeb-Edu rows. Each launch timed the last five updates. Stock Halo, the previous preset and the candidate rotated launch order. The comparison checks token and layout hashes and counts 286 updated parameters at every step.

| Tokens, batch 1 | Previous tokens/s | Candidate tokens/s | Raw change | Benchmark verdict | Candidate peak GiB |
| ---: | ---: | ---: | ---: | --- | ---: |
| 8,192 | 39,488 | 39,436 | -0.13% | Within noise | 23.21 |
| 16,384 | 42,263 | 42,563 | +0.71% | Within noise | 33.92 |
| 32,768 | 45,025 | 45,491 | +1.03% | Gain | 55.34 |

The preset selects the candidate at 32K for batch one. All ten losses matched the previous preset in every launch. Stock Halo reached 9,585 tokens/s at 8K and exhausted memory at 16K and 32K. [Measured rates, loss checks and fit outcomes](qualification.csv)

The new paired 32K traces measured 255.56 ms in the previous MLP and 247.56 ms in the candidate. Gate/up forward took 61.72 ms against 64.50 ms. Backward derivatives and packing took 28.22 ms against 33.18 ms. The profiled optimizer step fell from 722.59 to 714.32 ms. These traces each cover one complete optimizer step. [Paired MLP kernel groups](paired-trace.csv) · [Full-step profiles](profiles.csv)

To compare the selected preset with stock Halo, run the checkout in the Blackwell Halo image on one RTX PRO 6000. The command writes its configs, measurements and logs to the supplied scratch directory.

```bash
python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 32768 --batch 1 --out /tmp/lfm3-mlp-32k
```

Ruff, 37 focused CPU tests, the SM120 precision suite and the SFT training/export suite passed. The precision suite checked the joined output and all four input and weight gradients for exact equality against the previous path. The CPU conventions suite reproduced the GPT-OSS routing failure on the unmodified competition base. Hugging Face billed 41 single-GPU minutes and 8 CPU minutes, totaling $2.13. [Submitted workers, benchmark logs, profiler traces and billing](jobs.tar.xz)
