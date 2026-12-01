# LFM3

The dense `LiquidAI/LFM3-1.7B` learner interleaves width-seven causal convolutions with full and sliding-window attention. For SFT, use `examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml`. It pins Liquid's modeling code and trains on assistant turns in UltraChat. The checkpoint keeps its Hugging Face parameter names and tied embedding and output weights.

## Training memory

Each dense MLP retains its gate and up projections. Backward recomputes the elementwise SwiGLU product for the down-projection weight gradient. The input projections run once. A hook or adapter on the down projection selects the original module call so its output and gradients still reach the learner.

For BF16 and FP16 inputs, RMSNorm retains the input in its original dtype. Backward rebuilds the FP32 normalization with the same PyTorch reduction and the same cast before the learned scale. The full-width FP32 intermediates are released between layers.

Liquid's packed training convolution builds seven input values per token and channel and masks values from earlier documents. Halo checkpoints this operation. Backward rebuilds the windows with Liquid's original `einsum`, preserving its BF16 gradient reduction order. Only the active convolution needs its expanded windows in memory. Liquid's decoding path continues to update its own convolution cache.

## Model loading

Keep `trust_remote_code: true` and the recipe's `model_revision` for a base and change comparison. The loader identifies the published modeling file by its content, including when loaded from a local snapshot. A different remote modeling file keeps its own training operations.

With `trust_remote_code: false`, Halo uses Transformers' native LFM3. Its width-seven convolution runs through PyTorch because the image's external CUDA extension accepts widths two through four. Packed rows take `seq_idx` from the collator or derive boundaries from restarting `position_ids`. Halo inserts six zeros between documents for one grouped convolution and gathers the real tokens. Pass `use_cache=False` for a packed row. Generation on a single document uses Transformers' cache.

The released configuration expresses the full-attention half-head rotation as `default` with `partial_rotary_factor: 0.5`. Halo translates that combination to `proportional` for the native loader. The first 32 frequencies follow the full head width of 128, and the final 32 are zero. Sliding attention rotates the whole head. The native and remote implementations round rotary values differently, so use one loader on both sides of a measurement.

The learner's throughput and peak memory are awaiting measurement on competition hardware.

## Compare one packed SFT shape

From the checkout in the Halo image, choose a new directory on mounted scratch and run the comparison.

```bash
python -m scripts.benchmarks.lfm3.compare --out /scratch/lfm3-1k
```

The [comparison driver](../../scripts/benchmarks/lfm3/compare.py) runs the stock SFT entry point on the manifest's base commit and the checkout. Both use the same pinned Liquid code, packed FineWeb-Edu tokens, seed and fused AdamW. The default shape is 1,024 tokens at batch size 1 on one GPU. Each side runs ten training steps once to warm up, then three more times in alternating order. `comparison.json` records the loss checks, throughput and peak GPU memory alongside the launch logs.

Use `--seq` and `--batch` with a fresh output directory for each additional point. The [competition sweep](../../README.md#measuring-an-optimization) requires several lengths and the largest fitting batch at each length.
