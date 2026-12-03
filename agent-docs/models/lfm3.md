# LFM3

The [single-GPU SFT recipe](../../examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml) fine-tunes all weights of `LiquidAI/LFM3-1.7B` on assistant turns in UltraChat. It uses BF16, SDPA and one conversation per row. Run it inside the Halo image, with the output directory on mounted scratch.

```bash
python scripts/training/sft.py examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml --output_dir=/scratch/lfm3-sft
```

Keep `trust_remote_code: true` and the pinned revision when training or comparing checkpoints. Liquid's implementation supports the release's width-seven convolution during training and applies partial rotary embeddings in the full-attention layers. [LiquidAI modeling code](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/1da06bec6a819da10b54c67e5c90972b46d81871/modeling_lfm3.py)

The recipe uses the release's RMSNorm and loss. With `use_liger_kernel: true`, Halo fuses SiLU and the gate product between the three MLP projections on contiguous BF16 CUDA tensors. It rounds the SiLU result to BF16 before the product and rounds the incoming activation gradient before the SiLU derivative. Set `swiglu: false` in `liger_kernel_config` to use the release MLP. [Liger coverage](../optimization/liger-kernels.md)

## Step-time comparison

Run one packed FineWeb-Edu point from a clone of the competition branch with its Git history, inside the Halo image. Give each point a new directory on mounted scratch.

```bash
python -m scripts.benchmarks.lfm3.compare --out /scratch/lfm3-1k-b1 --seq 1024 --batch 1
```

Add `--attention flash_attention_2` to use FlashAttention 2 on both revisions. The driver exports the manifest's base commit and bakes the dataset once. It runs both checkouts on the same rows, writes the per-launch logs and records median seconds per step and loss checks in `comparison.json`.
