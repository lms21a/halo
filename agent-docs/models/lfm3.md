# LFM3

The [single-GPU SFT recipe](../../examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml) fine-tunes all weights of `LiquidAI/LFM3-1.7B` on assistant turns in UltraChat. It uses BF16, SDPA and one conversation per row. Run it inside the Halo image, with the output directory on mounted scratch.

```bash
python scripts/training/sft.py examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml --output_dir=/scratch/lfm3-sft
```

Keep `trust_remote_code: true` and the pinned revision when training or comparing checkpoints. Liquid's implementation supports the release's width-seven convolution during training and applies partial rotary embeddings in the full-attention layers. [LiquidAI modeling code](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/1da06bec6a819da10b54c67e5c90972b46d81871/modeling_lfm3.py)

The recipe uses the release's RMSNorm and loss. Set `fused_linear_cross_entropy: true` in `liger_kernel_config` to score labeled training batches directly from the hidden states and output weights. Liger shifts the labels, ignores masked tokens and supports the trainer's token-count normalization. Generation still projects the requested logits. With `use_liger_kernel: true`, Halo fuses SiLU and the gate product between the three MLP projections on contiguous BF16 CUDA tensors. It rounds the SiLU result to BF16 before the product and rounds the incoming activation gradient before the SiLU derivative. Set `swiglu: false` in `liger_kernel_config` to use the release MLP.

Halo rotates BF16 query and key heads in one kernel. It reads the supplied cosine and sine tables, including the identity tail on full-attention layers. The pinned release computes the rotation in FP32 and rounds each gradient contribution before adding them. Set `rope: false` in `liger_kernel_config` to use the release rotary. [Liger coverage](../optimization/liger-kernels.md)

## Step-time comparison

Run one packed FineWeb-Edu point from a clone of the competition branch with its Git history, inside the Halo image. Give each point a new directory on mounted scratch.

```bash
python -m scripts.benchmarks.lfm3.compare --out /scratch/lfm3-1k-b1 --seq 1024 --batch 1
```

On an RTX PRO 6000 Blackwell, `--precision packed-int4` uses E4M3 projections and stores both MLP gates in four bits per activation for backward. It requires a packed token count divisible by 128. Add `--fused-rms-norm` to fuse the hidden, query and key normalizations on the same card. Both checkouts run the Halo trainer with SDPA and fused PyTorch AdamW. The candidate also uses fused cross-entropy.

```bash
python -m scripts.benchmarks.lfm3.compare --seq 8192 --batch 1 --precision packed-int4 \
  --gated-conv --fused-loss --fused-rms-norm --loss-chunk-multiplier 16 --out /scratch/lfm3-packed-mlp-8k
```

For a single 8K, 16K or 32K packed row on SM120, `--precision nvfp4-backward` uses native NVFP4 matrix multiplies for the gate/up input gradient and all three MLP weight gradients. The gradient into the gated activation uses FP8. The MLP saves both gate activations in FP8. Convolution projections keep BF16 forward products and use FP8 input and weight gradients. The vocabulary loss uses FP8 logits and an NVFP4 weight gradient. Pass `--fused-loss --loss-chunk-multiplier 16 --gated-conv --fused-rms-norm --head-attention flex_attention` at all three lengths. At 32K, also pass `--fused-gate-up` for the joined gate and up projections. The MLP applies the inverse packing multipliers inside its NVFP4 backward matrix products. The gradient multipliers were calibrated for the token-mean loss on the pinned LFM3-1.7B checkpoint. The trainer warms each packed kernel before the first optimizer step. The [full-step profiles and runs](../../competition/development/lfm3-step-profile/) record the comparison with the earlier NVFP4 recipe.

On the single-row NVFP4 path, the vocabulary loss processes 4,096 tokens per chunk. The 32K training run used 0.74 GiB more peak GPU memory than the 1,024-token chunk. RMSNorm backward writes the input gradient into a separate buffer. On PyTorch 2.11 the single-row NVFP4 path adds the residual gradient during this write at the two pre-normalizations in each decoder layer. The same path projects the attention query, key, value and output gate together in BF16. Query and key normalization read the strided slices directly, while FlexAttention receives a compact value tensor. [Kernel timings and full-step runs](../../competition/development/lfm3-step-profile/mlp/norm-and-vocabulary/)

The single-row NVFP4 recipe gives cuBLASLt a separate 128 MiB workspace per CUDA stream before model loading. This lets PyTorch choose its matrix multiplication kernels with a larger scratch budget. Full determinism or an explicit `CUBLAS_WORKSPACE_CONFIG`, `CUBLASLT_WORKSPACE_SIZE` or `TORCH_CUBLASLT_UNIFIED_WORKSPACE` setting takes precedence.

For aligned multi-row updates between 8,192 and 32,768 total tokens the RTX preset selects `nvfp4-mlp`. This mode changes the MLP alone. It keeps each packed row separate in attention and in the token-mean loss. Both NVFP4 MLP modes accumulate the paired forward gate and up projections in FP32 and pack the FP8 and transposed NVFP4 operands from a shared BF16 read. [MLP measurements](../../competition/development/lfm3-step-profile/mlp/)

The RTX PRO 6000 preset selects `nvfp4-backward` for one 8K, 16K or 32K row. At 64K it uses `packed-int4` with fused RMSNorm. At 64K it also checkpoints attention and eight gated convolutions spaced across the model to fit the 96 GB card. At 64K and above the comparison packs the first 4,096 source documents. At 8,192 or more tokens per optimizer update it also selects FlexAttention for the candidate. The stock comparison uses the recipe's SDPA backend. Pass `--head-attention flex_attention` to the development comparison to test the same backend change at another shape. Run `python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 8192 --batch 1 --out /scratch/lfm3-blackwell-8k` to reproduce it.

The driver applies `--attention` to both revisions. Stock Halo refuses an explicit FlashAttention request for this remote-code sliding-window model. The Blackwell trainer preset uses SDPA. The packed development replay below passes document boundaries directly to FlashAttention 2. The driver exports the manifest's base commit and bakes the dataset once. It runs both checkouts on the same rows, writes the per-launch logs and records median seconds per step and loss checks in `comparison.json`.

The [reference loss checks](../optimization/reference-benchmarks.md) judge the first step, the later steps and the mean loss across repeats. The step-1 gradient norm is diagnostic. Pass `--report-loss-drift-pct 0.05` to run deterministically and record how many paired steps exceed 0.05% separately from the verdict.

### Learner precision experiments

The development comparison selects `compact-fp8` for the candidate. Use `--precision bf16` to measure the previous Halo kernels or select another mode from the table. Ordinary SFT uses BF16 unless the recipe sets `lfm3_precision`. The optimizer updates the BF16 weights in every mode.

| Mode | Forward projections | Backward projections | Saved gates |
|---|---|---|---|
| `fp8-forward` | Row-scaled E4M3 | BF16 | BF16 |
| `fp8-backward` | BF16 | Per-axis E4M3 | BF16 |
| `int8-gates` | BF16 | BF16 | INT8, one scale per 128 values |
| `compact-fp8` | BF16 | Tensor-scaled E4M3 with a shared gate/up gradient GEMM | INT8, one scale per 128 values |

In both compact modes, the MLP backward pass reads the gate and up weights separately, computes one E4M3 scale for the pair and writes both directly into the transposed input-gradient operand. This removes the intermediate BF16 concatenation.

The `compact-block` mode also applies tensor-scaled E4M3 backward products to the attention and short-convolution linear projections. Attention, rotary, normalization and convolution still use their configured implementations.

For example, add `--precision compact-fp8 --steps 20` to the comparison command above. The SFT argument is `--lfm3_precision=compact-fp8`. Each mode warms its forward and backward kernels at load for a fixed token count per batch. Use full-parameter BF16 training on one SM89 or newer NVIDIA GPU with full packed batches and gradient checkpointing disabled. [MLP implementation](../../halo/kernels/lfm3/mlp_precision.py)

With `--fused-gate-up` or `lfm3_fused_gate_up: true`, the compact MLP reads the two existing BF16 projection weights in the same Triton kernel. Each token tile produces the SwiGLU input to the down projection and, when retained, the quantized gates for backward. The two projection outputs are rounded to BF16 inside the kernel. Both compact precision modes support this option.

With `nvfp4-backward` on SM120, the same flag interleaves 64 gate rows and 64 up rows per weight tile, with a separate FP8 scale for each projection. One matrix product computes both outputs. The SwiGLU backward kernel packs 64 tokens by 32 columns per tile. See the [32K MLP profile and per-context measurements](../../competition/development/lfm3-step-profile/iteration/mlp-32k/) for the RTX PRO 6000 preset.

For selective MLP recomputation, pass `--retain-mlp-layers N` to the comparison or set `lfm3_retain_mlp_layers: N` in the SFT recipe. In either compact mode, Halo spaces the N retained gate pairs across the decoder. Other MLPs save their BF16 input and rebuild the two projections and their quantized operands during backward. Zero recomputes every gate pair. Omitting the setting retains all pairs.

Pass `--fused-loss` to the comparison to enable fused linear cross-entropy on the candidate. The driver records both recipe hashes because the base revision has no LFM3 Liger applier.

For the width-seven convolution, pass `--gated-conv` or set `lfm3_gated_conv: true` in the SFT recipe. The BF16 training kernel fuses both gates with the depthwise filter. Each tap checks the row and document ID in forward and backward. Evaluation and cache updates use the release convolution.

To reduce saved attention activations, pass `--checkpoint-attention` or set `lfm3_checkpoint_attention: true`. Backward recomputes the attention projections and attention operation in each full and sliding layer. This option composes with MLP gate recomputation. Both options use full-parameter packed SFT on one GPU with whole-layer checkpointing disabled.

This command measures the combined path at 4K with all MLP gate pairs retained.

```bash
python -m scripts.benchmarks.lfm3.compare --out /scratch/lfm3-4k-gated --seq 4096 --batch 1 \
  --attention flash_attention_2 --gated-conv --fused-gate-up --fused-loss --loss-chunk-multiplier 16
```

Add `--loss-chunk-multiplier 8` to a comparison using `--fused-loss`, or set `lfm3_loss_chunk_multiplier: 8` in an SFT recipe that enables fused linear cross-entropy. This scales Liger's temporary logits budget. At 4,096 packed tokens and batch size one on the pinned model, multipliers 1, 4, 8, 16 and 32 process 128, 256, 512, 1,024 and 2,048 tokens per vocabulary projection. Larger chunks use more GPU memory and accumulate the head weight gradient fewer times per step. Omitting the setting uses Liger's default.

To trade convolution recomputation for GPU memory, combine `--gated-conv` and `--checkpoint-conv-layers N`. In the SFT recipe set `lfm3_gated_conv: true` and `lfm3_checkpoint_conv_layers: N`. Halo distributes the selected layers across the 13 short convolutions. During backward it rebuilds their projections and gated filter from the sublayer input. Zero is the default. For a memory-limited run, compare the [expandable allocator](../optimization/throughput-benchmarks.md#allocator-expandable-segments) at the same shape.

At 8,192 packed tokens and batch size one, checkpointing all 13 convolutions frees memory for saved MLP gates. The local RTX 4090 port retained four of the 24 gate pairs with AdamW on the GPU. The following command tests that allocation in the Halo comparison.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m scripts.benchmarks.lfm3.compare \
  --out /scratch/lfm3-8k-resident --seq 8192 --batch 1 --attention flash_attention_2 \
  --fused-gate-up --gated-conv --checkpoint-conv-layers 13 --checkpoint-attention \
  --retain-mlp-layers 4 --fused-loss --loss-chunk-multiplier 8
```

To test lower-precision AdamW moments on the GPU, add `--adamw-8bit` to the comparison. The candidate uses non-paged bitsandbytes AdamW. Transformers keeps embedding moments in FP32, and bitsandbytes keeps small parameter states in FP32. In a training recipe set `optim: adamw_bnb_8bit` and `bf16_optimizer: false`. The comparison baseline uses fused PyTorch AdamW. In the 8K command above, the local RTX 4090 port fit 22 retained gate pairs with `--adamw-8bit --retain-mlp-layers 22`. Retaining 23 pairs exhausted GPU memory.

Pass `--offload-moments` to keep the candidate's AdamW moments in pinned host memory when the pack fits the first update and runs out of memory on the next one. The SFT recipe takes `optim: offloaded_adamw`. The GPU updates the weights with stock fused AdamW. [Optimizer and checkpoint details](../optimization/offloaded-adamw.md)

The following command tests an 8K pack with FlashAttention 2, fused loss, recomputation in attention and every MLP, and host optimizer moments.

```bash
python -m scripts.benchmarks.lfm3.compare --out /scratch/lfm3-8k-offload --seq 8192 --batch 1 --attention flash_attention_2 --gated-conv --fused-loss --retain-mlp-layers 0 --checkpoint-attention --offload-moments
```

Use `--offload-gib 4` in place of `--offload-moments` to cap host moment pairs at 4 GiB. Retaining more MLP gates increases GPU memory use at a given host budget.

### Local Ada replay

The RTX 4090 development benchmark trains the pinned LFM3 release on single-GPU, batch-one FineWeb-Edu packs. Run one fresh process per measurement. Use a new output filename on scratch each time.

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True python -m scripts.benchmarks.lfm3.ada \
  --seq 8192 --packing-seed 42 --out /scratch/lfm3-ada-8k.json
```

The RTX 4090 measurements use 8,192 and 16,384 tokens. Add `--reference` to run BF16 on the same rows, or `--local-files-only` to use a cached checkpoint and dataset. The default run records ten full optimizer updates and times steps six through ten. Compare the batch hash and loss series for each packing seed. The allocator cap is 22.1875 GiB.

The Ada path saves the two MLP gates in four bits each, accumulates short E4M3 products into FP32, and computes cross-entropy over the full vocabulary. The nonpaged AdamW update clips once per row and keeps the optimizer state on the GPU. At 16K, the benchmark can split a pack at the document boundary nearest its midpoint. Each subrow contributes in proportion to its supervised target count. Longer subrows use selective checkpointing. A single document keeps all of its attention edges.

This replay exercises Halo kernels through a local training loop. Use the step-time comparison above for measurements through the Halo SFT trainer on competition hardware.

On an RTX PRO 6000 Blackwell (SM120), the replay uses the native scaled matrix multiply for the MLP backward pass and the vocabulary projections. Use `--seq` to select 1K, 2K, 4K, 8K, 16K or 32K tokens. The 96 GB card can process a 16K row in one pass. Run the BF16 control with the same allocator cap, packing seed and retained activations.

```bash
export PYTORCH_ALLOC_CONF=expandable_segments:True
python -m scripts.benchmarks.lfm3.ada --seq 16384 --cap-gib 90 --whole-row --out /scratch/lfm3-blackwell-16k.json
python -m scripts.benchmarks.lfm3.ada --seq 16384 --cap-gib 90 --reference --keep-activations --out /scratch/lfm3-bf16-16k.json
```
