# Fast Single-GPU Post-Training for LFM3-1.7B on Blackwell

Team lead: @lms21a

White Circle Halo Competition · Hugging Face optimization (`opt-hf`) · SFT step time

---

## Why LFM3-1.7B?

Post-training is often known as the place where a model becomes more like an assistant. It learns to speak natively in a chat interface rather than acting like autocomplete, unlocks its reasoning potential through RL runs that develop its train of thought, and can develop distinct personalities or character through sufficient mid-training. However, unlike pre-training, we actually have no control over the model's architectural performance in post-training (beyond controlling the number of tokens it generates through different reasoning efforts or choosing an instruction model). After pre-training, the model has a fixed architecture that has already gone through trillions of tokens of data and usually continues unmodified into post-training. Because of that, the base architecture matters enormously for both inference and training performance across SFT and RL.

For this reason, we chose to bring Liquid AI's `LiquidAI/LFM3-1.7B` into Halo and optimize it as a baseline. There are two reasons behind this:

1. **An extremely efficient architecture for single-GPU SFT and RL.** Compared to pure-attention models in the Qwen3 family, LFM3-1.7B is a compact tri-hybrid model where more than half of the network avoids attention altogether — there are only 6 full attention layers in the entire model. That translates directly to faster training steps and faster rollouts on a single GPU.
2. **Sufficient pre-trained knowledge for fast, low-scale experimentation before scaling up.** Efficiency alone doesn't help if you have to worry about the model's intelligence and reasoning. LFM3-1.7B was pre-trained on roughly 22 trillion tokens — split across web and synthetic data, code, math, science, and curated mid-training data with agentic tool-calling traces and context extension up to 256K. Unlike tiny toy models that collapse on coding, math, or multi-step instruction following, LFM3-1.7B has enough capacity to make small post-training experiments worthwhile: testing data mixes, running synthetic pipelines, validating reward functions, or debugging RL runs. That lets you experiment and iterate quickly — which is the name of the game in machine learning.

### The LFM3-1.7B Architecture

As mentioned above, LFM3-1.7B has only **6 full attention layers**. In total, the model has **24 decoder layers** with a hidden size of `2048`, an intermediate size of `7680` (SwiGLU MLP in every layer), a tied **128K-token vocabulary** (`128,000` tokens), and **sandwich RMSNorm** (`use_sandwich_norm = true`, normalizing both before and after each sublayer).

There are three token-mixing block types interleaved across those 24 layers:

- **13 Gated Short Convolutions (~54% of the stack):** Width-7 depthwise convolutions (`conv_L_cache = 7`) with a `2048 → 6144` input projection, multiplicative gating, and a `2048 → 2048` output projection — which Liquid attributes to much of the model's efficiency (`O(1)` per-token state, linear scaling).
- **5 Sliding-Window Attention layers (~21% of the stack):** 16 query heads, 4 key/value heads (4:1 GQA, `head_dim = 128`), QK-RMSNorm, a 16-channel per-head output gate, standard RoPE (`theta = 10,000`), and a `256`-token sliding window. Sliding-window attention has become one of the new norms for efficient architectures as we scale context lengths to a million tokens and beyond.
- **6 Full Global Attention layers (~25% of the stack):** The same 16:4 GQA, QK-RMSNorm, and per-head output gating, paired with **partial RoPE** (`partial_rotary_factor = 0.5`, `theta = 1,000,000` — rotating the first 64 dimensions and leaving the other 64 unrotated) to support contexts up to 256K.

Because of this architecture and our goal of fast experimentation, we should be able to achieve [an extremely fast theoretical tokens-per-second rate for SFT updates](#appendix-theoretical-bf16-and-fp16-sft-ceiling) (~48,000 tokens/s at 100% dense BF16/FP16 utilization on a single RTX PRO 6000 Blackwell).

### Setting Up the Baseline

Out of the box, stock Halo (`2e91de0e`) does not provide dedicated support for `LiquidAI/LFM3-1.7B` — it loads through `trust_remote_code: true` with no LFM3-specific kernels or recipes. Before optimizing anything, we needed to establish a clean, unmodified baseline across the full SFT benchmark grid (sequence lengths 1K through 32K at batch size 1 and the largest batch stock Halo fits) on one 96 GB RTX PRO 6000 Blackwell (SM120).

Our naive baseline achieved the following results on packed FineWeb-Edu rows (median of 3 repeats per point):

| Sequence Length | Batch Size | Naive Baseline (tokens/s) | Baseline Peak VRAM (GiB) |
| ---: | ---: | ---: | ---: |
| 1,024 | 1 | 9,997.9 | 14.90 |
| 1,024 | 14 | 7,120.7 | 86.66 |
| 2,048 | 1 | 12,430.0 | 20.16 |
| 2,048 | 7 | 7,136.3 | 86.66 |
| 4,096 | 1 | 11,816.4 | 30.81 |
| 4,096 | 3 | 7,718.0 | 75.14 |
| 8,192 | 1 | 9,561.2 | 52.63 |
| 16,384 | 1 | OOM | — |
| 32,768 | 1 | OOM | — |

As you can see, we are quite a bit off our theoretical maximum — even for BF16/FP16 (~48,000 tokens/s, meaning the naive baseline sits at roughly **15–26%** of the dense BF16 roofline where it fits at all). Our goal for this optimization track is to close that gap without breaking numerical parity, batch/layout equivalence, or standard checkpoint export.

---

## Targeting the Hardware: Three Optimization Goals

To actually utilize a single 96 GB RTX PRO 6000 Blackwell (SM120) on `LiquidAI/LFM3-1.7B`, we organized our work around three core goals: **optimum configuration**, **precision without quality reduction**, and **memory efficiency**.

### 1. Optimum Configuration

Machine learning is notorious for its many buttons and dials. Between training runs, kernel backends, and hardware-specific parameters that all depend on context, configuration can quickly feel overwhelming — yet it is one of the highest-leverage parts of optimization. To maximize `LFM3-1.7B`'s GPU utilization on a single RTX PRO 6000 Blackwell (SM120), we targeted two major configuration bottlenecks:

- **Document-aware attention and convolution:** Auto-selected FlashAttention-4 targets datacenter Blackwells (SM100/SM103), not the RTX PRO 6000 (SM120), and Halo's default attention selector blocks FlashAttention-2 on remote-code sliding-window models (`remote_code_flash_loses_window`), forcing LFM3 onto dense PyTorch SDPA in the naive baseline. We do not want to run dense attention over packed multi-document rows — it pays for the full `T × T` matrix regardless of document boundaries and throws away the efficiency of LFM3's sliding-window layers. Wiring **variable-length FlashAttention-2** directly into the packed decoder lets us pass packed document offsets and actually take advantage of LFM3's `256`-token sliding-window attention (with causal masking on the 6 global layers), paired with a **document-aware fused width-7 gated short convolution** so convolution taps respect the same document boundaries.
- **Tuning library workspaces and kernel schedules:** After a 1,224-config sweep, we realized PyTorch's default cuBLASLt workspace was preventing cuBLASLt from choosing the fastest SM120 NVFP4 kernels. Allocating **128 MiB per stream** cut the three NVFP4 MLP backward products from **97.4 → 79.7 ms** (**+4.42%** end-to-end at 32K with identical loss). We also retiled the MLP derivative/packer kernel (`0.575 → 0.454 ms/layer`), widened tiled vocabulary chunks to 4,096 tokens, joined the `Q, K, V, gate` attention projections, interleaved 64 gate + 64 up rows into a single tiled FP8 projection, and added single-batch CPU dataloader prefetching.

### 2. Precision Without Quality Reduction

Theoretically, a perfect BF16 implementation on one RTX PRO 6000 Blackwell GPU (`503.8 TFLOP/s` dense peak) caps out around **48,000 tokens/s**, and in realistic settings we expect closer to **33,000–38,000 tokens/s** given measured BF16 cuBLAS rates (**363–397 TFLOP/s**). In contrast, we can get far more compute out of native SM120 **NVFP4** (**2,015.2 TFLOP/s** dense peak — measuring **969–1,164 TFLOP/s** on LFM3's MLP shapes), so we targeted lower precision while staying strictly within Halo's **0.5% mean-loss bound**.

- **Drawing the line between forward and backward:** Our straightforward forward NVFP4 implementation immediately violated those bounds. Moving both SwiGLU MLP input projections (gate and up) to NVFP4 increased 8K mean training loss by **+1.46%** against BF16 — well past our 0.5% limit, even with a 16-wide Hadamard rotation.
- **FP8 (E4M3) for forward and saved gates:** To stay within our loss floor, we kept forward projections in BF16/FP8 and saved the MLP gates in **FP8 (E4M3)**.
- **Native NVFP4 for backward matrix products:** While testing, we also determined that we can move the heavy **backward** matrix products — MLP `dX`/`dW`/`dP`, convolution and attention backward projections, and our tiled 128K vocabulary `dW` and `dX` — onto native **NVFP4** (with output scales folded into the matrix epilogue). This kept mean loss safely within Halo's reference bounds (`+0.386% to +0.413%` vs. the naive baseline over steps 2–10 on the NVFP4 shapes) while pushing throughput past the GPU's dense BF16/FP16 roofline.

*Note: The theoretical throughput of NVFP4 is still substantially higher than what we reach here, and our conservative loss floor is not the only factor limiting how far we pushed it. Lower-precision kernels can remain mathematically sound, and investing further in numerical precision and scaling strategies could unlock even higher throughput — though without guarantees on downstream loss and gradient behavior across longer runs.*

### 3. Memory Efficiency

Memory efficiency mattered in two ways on Blackwell: **HBM bandwidth** (removing redundant reads, writes, and zero-clears every step) and **VRAM capacity** (fitting the longest sequence lengths and largest packed batches possible on a single 96 GB card). We tackled both:

- **Cutting HBM round-trips and sandwich-norm traffic:** `LFM3` uses sandwich norms (`use_sandwich_norm = true`), and naively this architecture triggered **119 RMSNorm input-gradient zero-clears** (`6.97 ms` at 32K context) that Liger's backward kernel completely overwrote anyway. On top of that, autograd launched **81 separate kernels** just to add **128 MiB** BF16 residual gradient tensors. Dropping those zero-clears and fusing **QKV RMSNorm + RoPE**, **attention head gating**, and full **sandwich norms** (post-norm + residual add + next pre-norm) eliminated all 81 separate add kernels and cut total CUDA kernels from **2,687 → 2,540**, leading to a direct speedup. Additionally, because every backward projection needs the upstream gradient twice — **row-major** for `dX` and **transposed** for `dW` — we modified the short-convolution and QKV norm+RoPE backward kernels to emit **both NVFP4 layouts directly**, skipping intermediate BF16 HBM round-trips (+2.0% to +3.6% across all six shapes, bringing 32K down to **564.0 ms/step**).
- **Reducing overall VRAM:** We also reduced VRAM by taking advantage of several proven optimization techniques: tiling the 128K vocabulary loss and fusing sublayer boundaries. Those changes cut `8K × 1` peak VRAM from **52.63 → 22.73 GiB** and `1K × 14` from **86.66 → 30.58 GiB**, allowing `16K × 1` (**33.20 GiB**) and `32K × 1` (**54.13 GiB**) to fit without activation checkpointing. For **64K × 1**, adding 4-bit saved MLP gates, fused RMSNorm, and selective recomputation of attention and 8 convolution sublayers let us fit 64K sequences (previously OOM) at **31,427 tokens/s** and **66.12 GiB** peak VRAM.

---

## Results

Taking advantage of the optimizations above — along with several smaller improvements in our repository history — we ran our final benchmark on one **96 GB RTX PRO 6000 Blackwell Server Edition**. Every run updated all 286 parameter tensors of `LiquidAI/LFM3-1.7B` using fused PyTorch AdamW at a `2e-5` constant learning rate (seed 42) on identically packed FineWeb-Edu rows, timing steady-state steps 6 through 10 of 10 updates.

| Sequence × Batch | Naive Baseline (tok/s) | Final (tok/s) | Speedup | VRAM Reduction |
| --- | ---: | ---: | ---: | ---: |
| 1,024 × 1 | 9,997.9 | **10,608.7** | **1.06×** | 14.90 → **14.18 GiB** (-4.8%) |
| 1,024 × 14 | 7,120.7 | **53,773.1** | **7.55×** | 86.66 → **30.58 GiB** (-64.7%) |
| 2,048 × 1 | 12,430.0 | **14,809.9** | **1.19×** | 20.16 → **14.94 GiB** (-25.9%) |
| 2,048 × 7 | 7,136.3 | **53,690.7** | **7.52×** | 86.66 → **30.58 GiB** (-64.7%) |
| 4,096 × 1 | 11,816.4 | **14,356.0** | **1.21×** | 30.81 → **19.88 GiB** (-35.5%) |
| 4,096 × 3 | 7,718.0 | **51,759.6** | **6.70×** | 75.14 → **27.96 GiB** (-62.8%) |
| 8,192 × 1 | 9,561.2 | **48,049.1** | **5.02×** | 52.63 → **22.73 GiB** (-56.8%) |
| 16,384 × 1 | OOM | **53,591.2** | Fits (baseline OOM) | OOM → **33.20 GiB** |
| 32,768 × 1 | OOM | **58,017.2** | Fits (baseline OOM) | OOM → **54.13 GiB** |

Some highlights:

- At 32K, **58,017 tokens/s** surpasses the RTX PRO 6000's **~48,000 tokens/s** theoretical dense BF16/FP16 roofline and reaches roughly **36%** of the theoretical all-NVFP4 / BF16-attention ceiling (~162,000 tokens/s) — and even at `8K × 1` (**48,049 tokens/s**, **5.02×** the naive baseline) we already cross that dense BF16 ceiling while staying within Halo's 0.5% loss floor across all paired shapes.
- The jump between small single-row runs (`1K–4K × 1` at **1.06×–1.21×**) and larger updates (`8K × 1` and all max-batch rows at **5.02×–7.55×**) is intentional: the full `nvfp4-backward` path activates at **8,192+ aligned tokens per update**, where matrix compute dominates over kernel-launch overhead, while tiny single-row batches stay on BF16/compact-FP8.
- Selective checkpointing and 4-bit saved MLP gates allowed **64K × 1** sequences to fit on a single card for the 1.73B-parameter LFM3 model at **31,427 tokens/s** (`66.12 GiB`, where the naive baseline OOMs).
- Across all seven paired points, we achieved a **3.129×** geometric mean speedup over the naive baseline.

---

## Final Thoughts

From our commit history, you can see we made a wide range of optimizations — packing improvements, tiling changes, fused sublayers, and more — but in this writeup we wanted to focus on the three core components that transfer broadly across models: **optimum configurations** (like the 128 MiB per-stream SM120 cuBLASLt workspace and document-aware varlen attention), **mixed-precision backward implementations** (FP8 saved activations paired with native NVFP4 backward GEMMs), and **memory-efficient gradient packing** (dropping RMSNorm zero-clears, fusing sandwich norms, and emitting dual-layout NVFP4 gradients directly out of backward kernels). All of these principles apply across model architectures, can yield major speedups, and can be implemented while upholding strict numerical parity and clean HuggingFace checkpoint export. We hope the details here make it straightforward to carry these gains into other models in Halo. Thank you, White Circle, for this opportunity.

---

## Reproduction

Run inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on one 96 GB RTX PRO 6000 Blackwell with a fresh output directory on mounted scratch.

For a paired comparison against `base_commit` from a checkout with Git history:

```bash
PYTORCH_ALLOC_CONF=expandable_segments:True FLASH_ATTENTION_DETERMINISTIC=1 \
OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false \
python -m scripts.benchmarks.lfm3.rtx_pro_6000 \
  --seq 8192 --batch 1 --out /scratch/lfm3-8192x1
```

For the base-compatible single-command reproduction (running unmodified `scripts/training/sft.py` with `HALO_LFM3_NVFP4=1`, which `base_commit` ignores and our checkout enables; verified at ~2 minutes cold replay — `71.09 s` on base and `74.45 s` on head), see `run.command` in `competition/submission.yaml`.

### Limitations

- Single-GPU text SFT on `LiquidAI/LFM3-1.7B`; multi-GPU and multimodal paths are out of scope here.
- NVFP4 backward gradient scales target this pinned checkpoint and token-mean loss.
- Ten-step benchmark runs validate numerical parity against Halo's reference loss bands, not full-run downstream convergence.
- At 16K–64K, the naive baseline OOMs on this 96 GB card so there is no baseline loss or speedup ratio for those lengths; at 128K both sides OOM.

---

## Materials and Credits

- **Model & modeling code:** [LiquidAI/LFM3-1.7B at `1da06bec`](https://huggingface.co/LiquidAI/LFM3-1.7B/tree/1da06bec6a819da10b54c67e5c90972b46d81871)
- **Dataset:** [HuggingFaceFW/fineweb-edu (`sample-10BT`) at `87f09149`](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu/blob/87f09149ef4734204d70ed1d046ddc9ca3f2b8f9/sample/10BT/000_00000.parquet) — first 1,024 documents wrapped-packed (4,096 for 64K/128K), seed 42.
- **Prior code & libraries built on:** Our SimplePT LFM3 learner (`fee259a` for MLP/RoPE/gated short-conv kernels, `7145e1e` for precision modes), Halo's Liger integration at `base_commit`, Liger Kernel `0.7.0` (paired Q/K RoPE layout) and `0.8.4` (affine RMSNorm backward and fused linear cross-entropy), bitsandbytes `0.49.2` (non-paged 8-bit AdamW experiments), and our team's offloaded fused AdamW (`60f6efc7`).

## Platforms Used

- **Hugging Face Hub & Hugging Face Jobs:** Model/dataset hosting and all RTX PRO 6000 Blackwell (SM120) benchmarks, profiling runs, and GPU verification suites.
- **Local RTX 4090 (Ada):** Early kernel development and memory-constrained SFT experiments.
- **Coding agents:** Codex (GPT-6) for development and profiling analysis.

---

## Appendix: Theoretical BF16 and FP16 SFT Ceiling

We can compute the exact arithmetic roofline for `LiquidAI/LFM3-1.7B` on a single **RTX PRO 6000 Blackwell Server Edition (SM120)** directly from the model dimensions (`1,728,801,536` total parameters, of which `N = 1,728,413,696` sit in linear GEMMs: `1.132B` across the 24 MLPs, `262.1M` in the tied 128K `lm_head`, `218.1M` in the 13 short-conv projections, and `115.7M` in the 11 attention projections):

1. **Linear training FLOPs per token (`6·N`):** Forward (`2·N`) plus input and weight gradients (`4·N`) takes **`10.37 GFLOP/token`**.
2. **Causal attention FLOPs per token:** Each full-attention layer adds `6 · H · S` FLOP/token for a document of length `S` (forward `2·H·S` + backward `4·H·S` with `H = 2048`), and each sliding-window layer with window `W = 256` adds at most `12 · H · W` (`0.03 GFLOP/token` across all 5 SWA layers). Because LFM3 only has 6 full-attention layers, attention stays remarkably small:
   - **Packed FineWeb-Edu rows** (average document length ~700–1,400 tokens): attention is only **~0.11–0.20 GFLOP/token (~1–2%)**, giving **~10.5 GFLOP/token** total.
   - **Single uninterrupted 8K document** (`S = 8,192`): attention is `0.64 GFLOP/token` (5.8%), giving **`11.01 GFLOP/token`** total.
   - **Single uninterrupted 32K document** (`S = 32,768`): attention is `2.45 GFLOP/token` (19.1%), giving **`12.82 GFLOP/token`** — compared to **`20.03 GFLOP/token`** for a 24-layer pure-attention model of the same width.
3. **Dividing by hardware peak (BF16 / FP16):** Dense BF16/FP16 Tensor Core peak (with FP32 accumulate, no 2:4 sparsity) on the RTX PRO 6000 Blackwell Server Edition is **503.8 TFLOP/s** (NVIDIA RTX Blackwell PRO Architecture whitepaper, Appendix A). Dividing 503.8 TFLOP/s by the per-token FLOPs gives the theoretical 100%-utilization BF16/FP16 ceiling:
   - **Packed FineWeb-Edu (~10.5 GFLOP/token):** **~48,000 tokens/s**
   - **Single 8K document (`11.01 GFLOP/token`):** **~45,800 tokens/s**
   - **Single 32K document (`12.82 GFLOP/token`):** **~39,300 tokens/s** *(vs. ~25,100 tokens/s for an equivalent 24-layer pure-attention model)*

In practice, isolated dense BF16 cuBLAS GEMMs on this card measure **363–397 TFLOP/s** (~72–79% of theoretical peak), so a realistic pure-BF16/FP16 implementation tops out closer to **33,000–38,000 tokens/s** before accounting for norms, depthwise convolutions, attention, and AdamW. Breaking past the **~48,000 tokens/s** dense BF16/FP16 roofline requires moving matrix work into FP8 (**1,007.6 TFLOP/s** dense) and native Blackwell NVFP4 (**2,015.2 TFLOP/s** dense — 4× BF16).
