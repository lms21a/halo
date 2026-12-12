# How much attention does an 8K row need?

Team lead: @lms21a

White Circle Halo Competition · Hugging Face optimization (`opt-hf`) · SFT step time

Two rows of FineWeb-Edu took almost the same time to train in stock Halo. Both held 8,192 tokens. One contained 12 document segments and the other just six. In the second row, a single document ran for 4,933 tokens.

In a full causal attention layer, a segment of `n` tokens allows `n(n + 1)/2` query and key pairs per head. Add up the [recorded segments](development/lfm3-step-profile/iteration/attention-layout/target-contexts.tar.xz) and the second row allows nearly four times as many pairs.

| FineWeb-Edu row | Longest segment | Allowed pairs per head | Stock step | Optimized step |
| --- | ---: | ---: | ---: | ---: |
| Step 6 | 1,469 | 3,628,202 | 864.4 ms | 201.8 ms |
| Step 8 | 4,933 | 14,225,389 | 850.7 ms | 216.3 ms |

We measured the full optimizer step for LiquidAI/LFM3-1.7B on one RTX PRO 6000 Blackwell. Each time is the median of three launches at batch one. The pair counts describe which connections the mask permits. Actual GPU work also depends on how the kernel groups those pairs into blocks.

Across the five timed steps at 8K, we reached **4.14× stock throughput**. Peak allocation fell from 52.63 to 23.22 GiB and mean loss rose by 0.313%. Those numbers cover the whole preset, including changes outside attention.

## Where a document ends

On step 6, token 705 starts a new document. Attention must ignore the preceding 704 tokens. So must the short convolution, which can read six tokens back. At 8K we used FlexAttention to skip entire blocks of pairs that the mask excludes. We fused the convolution with its two gates and checked the document ID at every tap in both forward and backward passes.

For this 8K run we saved the feed-forward network's gate and up projections in FP8 and used NVFP4 for selected gradient products. The output layer still scored all 128,000 vocabulary entries. Processing 4,096 tokens at a time let us reuse the logits buffer halfway through the row.

At 64K we stored the gates in four bits and recomputed attention and eight convolution sublayers during backward. The five timed rows held 38 to 72 segments each. A single uninterrupted 64K document would be a different test.

## The full comparison with stock Halo

We used Halo's supervised fine-tuning trainer to update all weights. Each point compared stock Halo `2e91de0e` and our preset `abafa456` in the same job. After one warm-up per version, we rotated launch order across three repeats. We timed updates 6 through 10 in each launch and took the median of the three rates. Stock used PyTorch's scaled dot product attention.

We tested batch one and the [largest batch stock could fit](development/lfm3-nvfp4/base-capacity.json). OOM means the GPU ran out of memory. We rounded the [measurements](development/lfm3-step-profile/iteration/attention-layout/qualification.csv) conservatively in favor of stock.

| Tokens per row | Batch | Stock tokens/s | Preset tokens/s | Stock peak GiB | Preset peak GiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1,024 | 1 | 9,908.5 | 10,473.0 | 14.89 | 14.18 |
| 1,024 | 14 | 7,314.2 | 23,652.6 | 86.65 | 41.74 |
| 2,048 | 1 | 12,398.9 | 14,736.6 | 20.15 | 14.94 |
| 2,048 | 7 | 7,310.3 | 23,489.2 | 86.65 | 41.74 |
| 4,096 | 1 | 11,890.4 | 14,408.9 | 30.81 | 19.88 |
| 4,096 | 3 | 7,872.9 | 23,495.0 | 75.14 | 37.37 |
| 8,192 | 1 | 9,563.5 | 39,654.6 | 52.63 | 23.22 |
| 16,384 | 1 | OOM | 42,650.0 | — | 33.93 |
| 32,768 | 1 | OOM | 44,983.8 | — | 55.35 |
| 65,536 | 1 | OOM | 31,277.8 | — | 66.13 |
| 131,072 | 1 | OOM | OOM | — | — |

All seven shared points passed Halo's batch and loss checks. Packed layouts matched and the optimizer updated 286 parameter tensors each step. At 8K, mean loss over steps 2 through 10 rose from 2.66028 to 2.66861. Ten updates tell us little about convergence. At 16K through 64K only our preset fit, so we have no stock loss or speedup for those lengths.

## When a faster kernel fails the accuracy test

At 32K, one BF16 gradient tensor spans 32,768 tokens by 2,048 channels, or 128 MiB. Adding a residual gradient in a separate kernel means reading that tensor again. We folded the addition into the normalization kernel's final write and joined the attention projections. In [paired profiles](development/lfm3-step-profile/iteration/attention-layout/), we counted 81 separate kernels adding hidden state gradients in the previous preset. The combined change brought that count to zero and cut the profiled step from 736.82 to 723.28 ms.

At 32K, switching the gate and up projections from FP8 to NVFP4 cut their time from 3.24 to 2.98 ms per layer. We dropped that version because its outputs exceeded our error bound against BF16. We kept FP8 and interleaved the two sets of weights so one matrix multiplication produced both outputs. With a revised backward kernel, [throughput rose 1.03% at 32K](development/lfm3-step-profile/iteration/mlp-32k/). The 8K slowdown of 0.14% and 16K gain of 0.71% both fell within measurement noise.

## Packing gradients as we compute them

We passed document boundaries directly to variable-length FlashAttention-2 in `d8760e28`. In `14b2cb6b` the backward kernels for convolution and attention began writing each gradient twice, once in row order and once transposed. The next two matrix multiplications each need one of those layouts. This saved a round trip through a BF16 buffer. We also used NVFP4 to compute the vocabulary layer's input gradient and adjusted when the trainer combines the gate and up projections.

The [follow-up run](development/lfm3-step-profile/iteration/gradient-packing.log) compared two optimized versions. The first four rows show median tokens per second. The last two are single observations.

| Tokens × batch | Launches per version | Previous `d8760e28` | New `14b2cb6b` |
| --- | ---: | ---: | ---: |
| 8,192 × 1 | 3 | 45,898.5 | 47,188.6 |
| 16,384 × 1 | 3 | 50,707.6 | 52,470.8 |
| 32,768 × 1 | 3 | 56,516.9 | 58,102.5 |
| 1,024 × 14 | 3 | 51,389.3 | 53,245.6 |
| 2,048 × 7 | 1 | 51,993.6 | 53,136.0 |
| 4,096 × 3 | 1 | 50,035.2 | 51,049.7 |

Stock ran once at each of the four points it could fit. At 8K we averaged loss over steps 2 through 10 for each launch. The median of the three new runs was 0.417% above that single stock run. We still need a repeated comparison against stock across the full grid.

## Reproducing the 8K comparison

Halo has no LFM3 reference benchmark. Our [driver](../scripts/benchmarks/lfm3/rtx_pro_6000.py) exports the base commit and uses it to pack the data once for both versions. Start from a clean clone at `abafa456` with Git history. Run inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one 96 GB RTX PRO 6000. Choose a new output directory on mounted scratch.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True FLASH_ATTENTION_DETERMINISTIC=1 \
OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
python -m scripts.benchmarks.lfm3.rtx_pro_6000 \
  --seq 8192 --batch 1 --out /scratch/lfm3-8192x1
```

Read `comparison.json` for the repeats and checks. Change the row length, batch and output directory for each point. The driver exits with status 1 when either version runs out of memory. This development command requires the modified checkout. We still need a competition command that also runs from the base.

## Materials and credits

We used [LiquidAI/LFM3-1.7B at 1da06bec](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/1da06bec6a819da10b54c67e5c90972b46d81871) for weights, tokenizer and model code. We chose [FineWeb-Edu at 87f09149](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) to reuse Halo's reference sample. Wrapped packing used the first 1,024 documents of the linked `sample-10BT` shard, or 4,096 for 64K and 128K. We set both the training and data seeds to 42. Fused PyTorch AdamW used a constant learning rate of 0.00002.

We adapted the [gated convolution](../halo/kernels/lfm3/short_conv.py) from our SimplePT LFM3 learner at `fee259a` and the [precision kernels](../halo/kernels/lfm3/ada/swiglu.py) from `7145e1e`. SimplePT used Liger Kernel 0.7.0's paired query and key layout. We built on Halo's Liger integration and Liger Kernel 0.8.4's RMSNorm backward and fused cross-entropy.

## Platforms used

Hugging Face Hub hosted the model and data. We ran the comparisons and profiles on Hugging Face Jobs with one RTX PRO 6000 per GPU job. The [attention and normalization round](development/lfm3-step-profile/iteration/attention-layout/#grid-and-job-costs) used 107 GPU minutes and 15 CPU minutes for $5.38. We used a local RTX 4090 for early kernel experiments and Codex with GPT-6 for development and drafting.
