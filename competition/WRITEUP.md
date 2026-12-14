# RL as pathfinding on local x86-64 decompilation with Muse-Glimmer-30B

Team lead: @lms21a

White Circle Halo Competition, Meta post-training track (`ft-meta`), partner tracks `modal`, `nebius` and `openrouter`.

## RL as pathfinding

There are several known differences between reinforcement learning generally and reinforcement learning with LLMs. A few include a pre-trained prior instead of a blank policy, sparse outcome rewards over large token spaces, self-generated state, and tight anchoring to the base model. Seemingly, the current state of LLM post-training is more akin to pathfinding than teaching the model new facts from scratch or genuinely exploring the policy. A strong pre-trained and RL-tuned base model already holds a dense graph of partial skills, code patterns, and reasoning habits inside its weights. On a hard problem, a valid chain of thought acts as induction: effectively, the model is reasoning toward a strong final answer where the preceding tokens influence what comes out at the end. Several studies have shown the difference between `pass@1` and `pass@k` and questioned whether RL teaches the model brand new skills. Regardless, all of the information points to RL as pathfinding.

From this lens, we would be able to infer a few concepts regarding LLM post-training:

- Light SFT from a stronger teacher can hurt a capable model. With limited data, it disrupts the model's existing reasoning paths before there is enough volume to replace them.
- Curriculum design matters because pathfinding needs prompts on the mixed-outcome frontier, where `pass@k` is high even when `pass@1` is weak.
- Offline versus online RL then comes down to compute and exploration tradeoffs. Online methods like StableReinforce need fewer rollouts per prompt, yet cheaper KL-anchored offline GRPO can still win under a fixed GPU budget.

This writeup tests that thesis end to end on a concrete, execution-verifiable domain: post-training `meta-models/Muse-Glimmer-30B` in Halo to decompile Linux x86-64 assembly back into working C11.

## Why local x86-64 decompilation with Muse-Glimmer-30B

Security researchers, malware analysts and reverse engineers inspect stripped binaries every day where uploading disassembly to a third-party cloud API is off the table. Incident-response samples, proprietary firmware, embargoed vulnerabilities and air-gapped environments all call for a local model that can turn raw assembly into readable, behaviorally equivalent C on local hardware.

To meet this end, we evaluated three models initially on OpenRouter as a starting point for exploring our RL-as-pathfinding thesis using x86-64 decompilation as a testbed. We evaluated Meta Muse-Glimmer-30B, Thinking Machines Inkling-2-Mini, and OpenAI gpt-oss-20b on 24 pilot functions and 24 more difficult functions across GCC spanning the `-O0` and `-O2` flags. We had 48 prompts per suite evaluated at a temperature of `1.0` with a max token budget of 16,384, grading the first C block.

| Model | Pilot both `-O0`+`-O2` | Hard both `-O0`+`-O2` | Hard length-capped |
| --- | ---: | ---: | ---: |
| `meta/muse-glimmer-30b` | 87.5% | 29.2% | 8.3% |
| `thinkingmachines/inkling-2-mini` | 70.8% | 0.0% | 93.8% |
| `openai/gpt-oss-20b` | 58.3% | 0.0% | 39.6% |

From what we can see above, both the newer models, Thinking Machines Inkling-2-Mini and Meta Muse-Glimmer-30B, outperform the older OpenAI gpt-oss-20b on top of being larger models. We followed through with post-training Meta Muse-Glimmer-30B due to its more effective token usage and higher starting performance.

## Curriculum design and the mixed-outcome frontier

In the spirit of treating RL as pathfinding, when building our eval we wanted an evaluation that scales with curriculum difficulty. Our eval looks as follows:

- **Sandboxed execution grading**: Given a C function signature, Intel-syntax Linux x86-64 disassembly and any referenced read-only constants, the model outputs a freestanding C11 definition of `f`. Our grader compiles the recovered C with GCC, links it into a static test harness inside Bubblewrap and seccomp, and checks the return value and all 80 bytes of backing buffer against the original object across handpicked boundary cases and 64 randomized inputs.
- **Compiler difficulty ladder and cross-compiler transfer**: At `-O0`, stack slots and branches map closely to C statements; at `-O2`, `-O3` and `-Os`, loop unrolling, vectorization, strength reduction and branchless idioms obscure the source structure. Training strictly on GCC while holding out Clang gives a direct cross-compiler transfer test on identical algorithms.

Sampling four on-policy rollouts per prompt from base `Muse-Glimmer-30B` across our 5-stage GCC training curriculum exposed the pathfinding space directly.

| Training stage | What it covers | Total trajectories | Pass@1 | Pass@4 | All-fail prompts |
| --- | --- | ---: | ---: | ---: | ---: |
| Stage 1 | Single representation or arithmetic rule | 72 | 94.4% | 100.0% | 0 |
| Stage 2 | Bounded scan or local transformation | 176 | 89.8% | 95.5% | 2 |
| Stage 3 | Interacting rules, state transitions and partial writes | 456 | 82.5% | 93.0% | 8 |
| Stage 4 | Nested searches, indirect lookups, recurrence and ties | 636 | 73.9% | 86.2% | 22 |
| Stage 5 | Coupled passes, selection and reconstruction | 528 | 47.2% | 68.2% | 42 |
| **Total** | **180 synthetic C11 functions (467 prompts × 4)** | **1,868** | **70.7%** | **84.2%** | **74** |

Based on our initial rollout audit, two things stood out right away:

1. `Muse-Glimmer-30B` already had working paths for this task, reaching `84.2%` `pass@4` overall. Even on Stage 5 prompts where `pass@1` was only `47.2%`, a large share fell into a trainable mixed frontier.
2. Across all failed rollouts, `62.7%` were length-capped at 16,384 tokens, while compile or runtime errors were rare. That implied the majority of our pathfinding would be guiding the model to complete solutions under 16k tokens.

## Light off-policy SFT disrupts native paths

Our first post-training attempt followed the standard recipe: distill reasoning traces from a stronger teacher and run LoRA SFT. Using Nebius Token Factory, we collected 467 single-turn, execution-verified traces from `zai-org/GLM-5.4` covering all 180 GCC training functions.

We trained two LoRA SFT runs on 1x B200 in Halo, updating attention and MLP adapters across all 52 language-model layers with completion-only loss over both reasoning and C outputs:

- **SFT Run 1**: Higher-rank LoRA over the unfiltered teacher traces.
- **SFT Run 2**: Lower-rank, gentler-learning-rate LoRA on a curated subset with overlong and telegraphic traces removed.

Both runs severely degraded `Muse-Glimmer-30B` on our 20-function GCC validation set, `val20`, and our 24-function hard development set, `hard24`.

| SFT run | `val20` pass | `val20` length-capped | `hard24` pass | `hard24` length-capped |
| --- | ---: | ---: | ---: | ---: |
| Run 1 base | 88.3% | 8.3% | — | — |
| Run 1 trained (best) | 76.7% | 18.3% | — | — |
| Run 2 base | 83.3% | 6.7% | 52.1% | 35.4% |
| Run 2 trained (best) | 58.3% | 20.0% | 25.0% | 56.3% |

Through the pathfinding lens, this failure is straightforward. `Muse-Glimmer-30B` already had functioning native paths for most of `val20` and over half of `hard24`. Light supervised fine-tuning on a foreign teacher's reasoning distribution overwrote its native termination and verification habits without enough data volume to rebuild an equally strong distribution from scratch. With tens of thousands of traces it would eventually recover and adopt the teacher's paths, but at a few hundred examples light off-policy SFT destroys more trails than it builds.

*Note: Recent papers report the same effect on SFT warm starts for reasoning models. [SFT or RL? An Early Investigation into Training R1-Like Reasoning Large Vision-Language Models](https://arxiv.org/abs/2504.11468) (Chen et al., 2025) shows how off-policy SFT cold starts induce rigid "pseudo reasoning paths" that degrade reasoning compared to direct GRPO. [Scalpel vs. Hammer: GRPO Amplifies Existing Capabilities, SFT Replaces Them](https://arxiv.org/abs/2507.10616) (Rajani et al., 2025) likewise shows that SFT overwrites existing weights whereas GRPO amplifies existing capabilities.*

## Offline GRPO versus online StableReinforce

With our SFT hypothesis out of the way, it was time to let the model pathfind over our curriculum dataset. We evaluated two RL regimes in Halo, both using the same LoRA layout across all 52 language-model layers.

### On-policy offline GRPO (`s36`)

We took the mixed pass/fail groups from base `Muse-Glimmer-30B`'s rollouts and assigned `+1.0` to passing completions, `0.0` to wrong-output or compile failures, and `-0.25` for exceeding the 16k length cap. Halo's `OfflineGRPOTrainer` ran on 1x B200 with a KL anchor against the frozen base weights, training over two epochs.

Across three paired development seeds, the step-36 checkpoint (`s36`, after one full epoch) beat base on every aggregate metric. Dev `both_levels`, the share of functions passing at both GCC `-O0` and GCC `-O2` across our combined `val20` and `hard24` set, rose from `43.9%` to `53.8%`, and total prompt passes rose from `66.4%` to `71.6%`.

### Online StableReinforce in Halo

To keep rollouts strictly on-policy as the adapter moved, we implemented our own adaptation of Thinking Machines' [StableReinforce](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/) directly inside Halo's GRPO trainers with 525 lines of CPU unit tests, since the original algorithm is non-public. The implementation brings three mechanisms into Halo:

- **Batch-centered single-rollout baselines** paired with fixed-length Dr.GRPO normalization. Batch centering has been shown effective in [FlashREINFORCE](https://arxiv.org/abs/2611.18627) (Hu et al., 2026) and gives higher performance-per-rollout in compute-limited settings. We wanted the most rollout-efficient setup possible, and [earlier experiments](https://lms21a.github.io/writing/hill-climbing-with-a-small-model/) already showed that batch centering pairs well with curriculum learning.
- **Score-centered Masked Importance Sampling**, following [Score Centering Stabilizes Off-policy Reinforcement Learning](https://arxiv.org/abs/2609.20807) (Marek & Ryabinin, 2026). Computed in a single loss forward pass, it tolerates asynchronous 1-step prefetch staleness and mixed-precision training-inference mismatch cleanly.
- **HTTP-only LoRA adapter hot-swapping** against a separate BF16 SGLang container on 2x B200 on Modal, with 48 Ray GCC grading workers.

We ran two KL-free online stages warm-started from `s36` without a length-cap penalty. Stage 1 ran 24 steps and 1,152 rollouts across all five GCC levels. Stage 2 ran 20 steps and 960 rollouts restricted to harder Stage 3 to 5 optimized prompts (`-O2`, `-O3` and `-Os`).

Numerically, training was very stable across all 44 online steps with no concerning fluctuations and zero episode errors. Even so, the model regressed from `s36` on our 3-seed development set in both stages.

Our runs suggest that searching online in this manner requires a larger GPU budget to pay off, and raise the question of whether further KL-anchored offline GRPO could reach a comparable point for less compute. Under a pathfinding view, these non-value-model algorithms appear to pull the policy toward a similar region regardless of the exact variant, pointing to compute budget and anchor discipline as the bigger levers here. Running 2x B200 continuously across 44 online steps took `6.16` hours of step time for 2,112 rollouts, whereas offline GRPO generated 1,868 rollouts in one batched vLLM pass on 1x B200. Dropping the KL anchor and length-cap penalty in the online stages also appears to have let Stage 2 drift away from `-O0` competence while chasing `-O3` paths.

## Full experimental results

For checkpoint selection, all checkpoints were scored on Modal with vLLM across three paired seeds on our combined `val20` and `hard24` development set.

| Method | Dev `both_levels` | Dev total pass | Dev raw pass | Dev length-capped |
| --- | ---: | ---: | ---: | ---: |
| Base `Muse-Glimmer-30B` | 43.9% | 66.4% | 40.1% | 22.2% |
| SFT Run 2 (curated, best, 1 seed) | 20.5% | 43.5% | — | 36.1% |
| **Offline GRPO (`s36`, selected)** | **53.8%** | **71.6%** | **50.3%** | **17.9%** |
| Online StableReinforce Stage 1 (`sr20`) | 45.5% | 70.4% | 44.4% | 18.2% |
| Online StableReinforce Stage 2 (`opt10`) | 48.5% | 69.4% | 47.2% | 18.5% |

Because `s36` led every alternative on 3-seed paired dev, we froze `s36` before touching `heldout-v1`.

### Frozen held-out benchmark

We evaluated base `Muse-Glimmer-30B` and the pre-selected `s36` checkpoint across three paired seeds on the frozen 80-function, four-compiler-column benchmark under identical vLLM serving.

| Model | Total pass | Both `-O0`+`-O2` | `gcc-O0` | `gcc-O2` | `gcc-O3` | `clang-O2` (transfer) | Length-capped |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base `Muse-Glimmer-30B` | 48.1% | 41.3% | **72.9%** | 45.4% | 37.5% | 36.7% | 37.9% |
| **`s36` (Offline GRPO)** | **50.3%** | **42.9%** | 71.7% | **47.5%** | **41.7%** | **40.4%** | **35.1%** |

| Held-out stage | Prompts | Base pass | `s36` pass |
| --- | ---: | ---: | ---: |
| Stage 1 (3 functions) | 12 | 88.9% | **91.7%** |
| Stage 2 (7 functions) | 28 | 72.6% | **82.1%** |
| Stage 3 (14 functions) | 56 | 77.4% | **82.1%** |
| Stage 4 (27 functions) | 108 | 52.2% | **54.9%** |
| Stage 5 (29 functions) | 116 | **20.1%** | 18.7% |
| **Total (80 functions)** | **320** | **48.1%** | **50.3%** |

Based on our final held-out results, two things stand out clearly:

- **Pathfinding transfers across compilers**: Even though training used GCC binaries only, `s36` transferred cleanly from GCC to held-out `clang-O2`, rising from `36.7%` to `40.4%` and beating base across all three seeds.
- **Cleaner exits and fewer dead-end loops**: Further training beyond the base model improved response termination and cut dead-end reasoning loops. Raw complete-response passes rose from `30.9%` to `34.1%`, and length-capped truncations dropped from `37.9%` to `35.1%`.

## Conclusion

Viewing post-training as pathfinding makes several common RL failures much easier to explain. Starting with a capable reasoning model like `Muse-Glimmer-30B` on a verifiable task where the model is not starting from a blank slate shows that even traces from a stronger teacher do not beat on-policy pathfinding at this data scale, which lifted 3-seed held-out passes from `48.1%` to `50.3%` and zero-shot Clang transfer from `36.7%` to `40.4%`.

Through this pathfinding lens, we would also expect similar disruptions from distillation. Distillation acts like shortcutting the pathfinding route, using traces from a model that has already explored the right direction. With enough data, those traces can take the model further along the path, whereas with very few samples, that shortcut is unlikely to be needed.

Alongside testing this RL-as-pathfinding lens, we contributed our adaptation of online StableReinforce directly to Halo so runs can use rollouts more efficiently per prompt while tolerating asynchronous updates and mixed-precision training. Thank you, White Circle, for this opportunity.

## How to reproduce

All training runs execute inside Halo (`public.ecr.aws/whitecircle/halo:blackwell-1.3.0`) on 1x B200 for SFT and offline GRPO, or 2x B200 for online StableReinforce.

1. Generate `K=4` on-policy rollouts and train `s36` on Modal:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/decompilation/modal_train_offline_grpo.py \
  --run-name grpo1-r16-k4
```

Or run the Halo trainer directly inside the Blackwell image after building the rollout dataset with `competition/decompilation/build_offline_grpo.py`:

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py \
  competition/decompilation/muse-glimmer-30b-decompilation-offline-grpo-lora.yaml
```

2. Evaluate base and `s36` on the frozen held-out suite (`heldout-v1`):

```bash
python competition/decompilation/pilot.py evaluate --suite heldout --first-c-block \
  --temperature 1 --max-tokens 16384 \
  --endpoint "${PILOT_ENDPOINT:-http://localhost:8000/v1}" \
  --model "${PILOT_MODEL:-meta-models/Muse-Glimmer-30B}" \
  --seed "${PILOT_SEED:-42}" --save-answers "$(mktemp -d)/answers.jsonl"
```

For concurrent 1x B200 vLLM evaluation on Modal:

```bash
MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/decompilation/modal_eval_vllm.py \
  --prompts /mnt/halo/datasets/hf-heldout-decompilation-v1/data/test.jsonl \
  --out-dir /mnt/halo/evals/heldout-v1-final-s36 \
  --loras "s36=/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-offline-grpo-grpo1-r16-k4/checkpoint-36" \
  --seeds "42,43,44"
```

3. Run the Halo StableReinforce CPU unit tests:

```bash
pytest -m cpu tests/cpu/grpo/test_stablereinforce.py
```

## Limitations

- All suites consist of synthetic, freestanding single-function Linux x86-64 C11 programs without external library calls, writable global state or multi-function call graphs.
- Execution grading checks handpicked boundary inputs plus 64 randomized inputs, which does not prove equivalence over all possible inputs.
- Over one third of `heldout-v1` prompts still hit the 16k output cap on both models, dropping from `37.9%` on base to `35.1%` on `s36` and concentrated in Stage 5 optimized assembly. We did not train or evaluate at a 32k cap.
- `s36` trails base slightly on `gcc-O0`, at `71.7%` versus `72.9%`, and on Stage 5, at `18.7%` versus `20.1%`; its gains come from `-O2`, `-O3`, cross-compiler `clang-O2`, Stages 1 to 4 and raw format compliance.
- Both online StableReinforce stages ran without a KL anchor or length-cap penalty. We did not have compute budget remaining to rerun online StableReinforce with a KL anchor and length-cap reward.

## Third-party models, datasets and code

- **Trained LoRA checkpoint (`s36`)**: [lukas-slif/muse-glimmer-30b-decompilation-grpo-s36](https://huggingface.co/lukas-slif/muse-glimmer-30b-decompilation-grpo-s36).
- **Published datasets**: [lukas-slif/x86-64-decompilation-grpo-train](https://huggingface.co/datasets/lukas-slif/x86-64-decompilation-grpo-train) (on-policy offline GRPO rollouts) and [lukas-slif/heldout-x86-64-decompilation-v1](https://huggingface.co/datasets/lukas-slif/heldout-x86-64-decompilation-v1) (frozen 80-function four-compiler-column eval).
- **Base model**: `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`.
- **Teacher model**: `zai-org/GLM-5.4` served via Nebius Token Factory, used for the off-policy SFT study.
- **Screening baselines**: `meta/muse-glimmer-30b`, `thinkingmachines/inkling-2-mini` and `openai/gpt-oss-20b` on OpenRouter.
- **Training framework and containers**: White Circle Halo (`competition` branch at `2e91de0e3aab1387d608845ecc3ec119c7924775`), `public.ecr.aws/whitecircle/halo:blackwell-1.3.0`, `public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0` and `public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0`.
- **Toolchain**: GCC `11.3.0` (`Ubuntu 11.3.0-1ubuntu1~22.04`), Ubuntu Clang `15.0.7`, GNU binutils `2.38`, Bubblewrap and seccomp.
- **StableReinforce reference**: Our own adaptation inspired by Thinking Machines' non-public [StableReinforce](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/), combining a batch-centered single-rollout baseline, Dr.GRPO normalization and Score-Centered Masked Importance Sampling from our team's SimplePT implementation.
- **Coding agents**: Codex (`GPT-6`).

## Platforms used

- **Modal**: Ran all GPU post-training, on-policy rollout generation and paired vLLM evaluations on B200 GPUs backed by Modal Volume v2 `halo-decompilation-runs`. Work included two 1x B200 LoRA SFT runs, 1x B200 offline GRPO rollout and training runs, two 2x B200 online StableReinforce stages totaling 44 steps and 2,112 online rollouts over 6.16 hours of step time, and 12 paired vLLM evaluation sweeps across `val20`, `hard24` and `heldout-v1` (including `base` seed 44).
- **Hugging Face Jobs**: Ran the final `s36` seed 44 `heldout-v1` evaluation (320 prompts) on 1x `h200` (`vllm/vllm-openai:v0.32.0`, 30 minutes wall time) and hosts the `s36` LoRA checkpoint and competition datasets.
- **Nebius Token Factory**: Generated single-turn `zai-org/GLM-5.4` teacher reasoning traces for all 467 GCC training prompts, totaling 535 delivered responses yielding 467 passing traces across all 180 training functions.
- **OpenRouter**: Ran early multi-model screening across `meta/muse-glimmer-30b`, `openai/gpt-oss-20b` and `thinkingmachines/inkling-2-mini`, the 100-function `Muse-Glimmer-30B` curriculum baseline (200 prompts) and the initial 320-prompt `heldout-v1` reference baseline, totaling 664 API responses.
