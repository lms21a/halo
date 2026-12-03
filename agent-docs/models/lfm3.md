# LFM3

The [single-GPU SFT recipe](../../examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml) fine-tunes all weights of `LiquidAI/LFM3-1.7B` on assistant turns in UltraChat. It uses BF16, SDPA and one conversation per row. Run it inside the Halo image, with the output directory on mounted scratch.

```bash
python scripts/training/sft.py examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml --output_dir=/scratch/lfm3-sft
```

Keep `trust_remote_code: true` and the pinned revision when training or comparing checkpoints. Liquid's implementation supports the release's width-seven convolution during training and applies partial rotary embeddings in the full-attention layers. [LiquidAI modeling code](https://huggingface.co/LiquidAI/LFM3-1.7B/blob/1da06bec6a819da10b54c67e5c90972b46d81871/modeling_lfm3.py)

The recipe enables Halo's fused RMSNorm and uses the release's loss. The normalization rounds back to the activation dtype before multiplying by the learned weight. The [Liger coverage table](../optimization/liger-kernels.md) lists the kernel roles. Full-model GPU validation and step-time measurements are pending.

## Step-time comparison

Run one packed FineWeb-Edu point from a clone of the competition branch with its Git history, inside the Halo image. Give each point a new directory on mounted scratch.

```bash
python -m scripts.benchmarks.lfm3.compare --out /scratch/lfm3-1k-b1 --seq 1024 --batch 1
```

The driver exports the manifest's base commit and bakes the dataset once. It runs both checkouts on the same rows, writes the per-launch logs and records median seconds per step and loss checks in `comparison.json`.
