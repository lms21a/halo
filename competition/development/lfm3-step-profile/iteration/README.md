# Faster LFM3 kernel experiments on RTX PRO 6000

The 32K step at private commit `c13f1d40` took 736.55 ms in the profiler. The MLP used 251.13 ms. Its 24 paired gate/up projections took 63.84 ms, so this kernel would need to shed about 12% of its time to save 1% of the step. The trace also shows 13 BF16 convolution input projections taking 25.77 ms. [Projection calls and matrix dimensions](projection-trace.csv) · [Whole-step profiles](../mlp/norm-and-vocabulary/profiles.csv)

## Where the previous benchmark spent its time

The 11 points used 100 trainer launches. The point timers covered 69.62 minutes from preparation through the last repeat, excluding the separate profiling launches. Across the 80 launches that fit, 27.70 minutes elapsed between process startup and the synchronized start of training. The first optimizer update took another 18.75 minutes in aggregate. The five timed updates across those same launches took 4.68 minutes. The remaining time includes preparation, the intervening updates, process teardown and 20 out-of-memory launches. [Per-point time breakdown](trainer-timeline.csv)

The longest cold start was 4K × 3 at 329.48 seconds from process start through the first update. The logs leave a 296-second gap between parameter reporting and the next timestamp. They do not break down that gap by compiler or kernel. The previous 11-point qualification used 82 billed GPU minutes including startup and profiles. [Qualification records](../mlp/norm-and-vocabulary/)

## Screening a projection change

Use the Blackwell Halo image on one SM120 GPU. Copy the current kernel to scratch and edit the candidate there. The following command uses the packed activation and weight shapes from the learner at 8K, 16K and 32K. It compares every output byte, including both saved gates, then measures the passing candidates in shuffled order with CUDA events. The output includes individual samples, setup time, and failed byte or resource checks. Pass several candidate files in the same command to share setup.

```bash
cp halo/kernels/lfm3/ada/swiglu.py /scratch/candidate.py
python -m scripts.benchmarks.lfm3.projection_screen \
  --candidate /scratch/candidate.py --out /scratch/projection-times.json
```

Seven changes to the gate/up tile traversal and cache policy took 22.26 seconds together over all three contexts. Eleven changes to tile geometry, warp count and pipeline depth took 28.30 seconds in a second process. These times include the source patch, model-free process startup, CUDA setup, first kernel compilation, output checks and timing. Hugging Face queue and container startup are outside those clocks. All candidates produced identical output bytes in these tests. The best traversal at 16K saved about 0.22% of the profiled step if its isolated saving transferred to all 24 layers. The incumbent had the fastest 32K median in both sweeps. [All variants and timings](projection-kernels.csv)

For byte-preserving candidates near the benchmark's 1% noise band, use two real ten-update trainer launches on the same FineWeb-Edu data. Each launch warms both implementations at model load and alternates them by optimizer step. The second reverses the order. Use the packed `sft-head.yaml` and its model and dataset from the same RTX comparison. A fresh GPU job can prepare these once as the archived worker does. Run from the checkout and use a new directory on scratch.

```bash
trial=$(mktemp -d /scratch/lfm3-preview-XXXXXX)
for offset in 0 1; do
  REF_OUT="$trial/record-$offset.json" python -m scripts.benchmarks.lfm3.projection_steps \
    --candidate /scratch/candidate.py --offset "$offset" --out "$trial/arms-$offset.json" \
    /scratch/lfm3-32k/sft-head.yaml --lfm3_precision=nvfp4-backward \
    --lfm3_loss_chunk_multiplier=16 --lfm3_fused_rms_norm=true --lfm3_gated_conv=true \
    --output_dir="$trial/training-$offset"
done
python -m scripts.benchmarks.lfm3.projection_steps compare \
  "$trial/record-0.json" "$trial/record-1.json" "$trial/arms-0.json" "$trial/arms-1.json"
```

The comparison pairs the same optimizer step across launches and requires matching batch and layout hashes, recorded losses, gradient norms and parameter updates. Changing the projection reduction tile from 64 to 32 slowed the paired 32K step by 3.51%. Two independent, single-implementation launches measured a 3.55% slowdown. All four runs recorded identical losses and gradient norms at all ten steps. The two alternating launches together took 102.62 seconds following 20.40 seconds of shared data preparation. The two independent launches used another 65.62 seconds after the caches were warm. These development previews produce no competition result block. [Submitted worker inputs, per-step records and logs](projection-jobs.tar.gz)
