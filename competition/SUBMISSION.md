# Muse-Glimmer-30B LoRA for local x86-64 decompilation

This submission enters `ft-meta` with `meta-models/Muse-Glimmer-30B` at revision `1297fd7dfeac4598948a5d15886968435c81c2b7`, alongside partner tracks `modal`, `nebius` and `openrouter`. Team lead is @lms21a on private branch `codex/decompilation-pilot`; the public submission branch is pending final push.

## What changed and why

Security researchers and reverse engineers need local decompilation on sensitive or air-gapped binaries. We built a 5-stage, zero-overlap Linux x86-64 C11 decompilation curriculum with Bubblewrap + seccomp execution grading and tested four post-training regimes in Halo on `Muse-Glimmer-30B` LoRA at rank 16:

- **Off-policy GLM-5.4 SFT** regressed base accuracy on GCC dev across both runs even after length and quality curation, disrupting the model's native `to=self` reasoning paths.
- **KL-anchored on-policy offline GRPO Round 1, checkpoint `s36`** trained on 146 mixed pass/fail groups from 1,868 base rollouts with `kl_beta=0.05` and a `-0.25` length-cap penalty. It beat every alternative on 3-seed paired GCC dev, lifting `both_levels` from `19.33` to `23.67` out of 44 and total passes from `71.67` to `77.33` out of 108.
- **Offline GRPO Round 2 pooled** and **online StableReinforce**, implemented in Halo's GRPO stack with CPU unit tests and run across 44 online steps and 2,112 rollouts on Modal 2x B200, trailed `s36` on dev.

## Headline result on heldout-v1

Scored across 3 paired seeds, 42, 43 and 44, on the frozen 80-function, 320-prompt four-compiler-column suite under vLLM 0.32.0 at temperature 1.0 and 16,384 max tokens:

- **Total prompts passed out of 320**: `154.0` base to **`161.0`** `s36`
- **Both `gcc-O0` and `gcc-O2` out of 80**: `33.0` base to **`34.33`** `s36`
- **All 4 compiler variants out of 80**: `15.67` base to **`18.0`** `s36`
- **Zero-shot `clang-O2` transfer out of 80**: `29.33` base to **`32.33`** `s36`, alongside `58.33` to `57.33` on `gcc-O0`, `36.33` to `38.0` on `gcc-O2` and `30.0` to `33.33` on `gcc-O3`
- **Raw complete-response pass out of 320**: `99.0` base to **`109.0`** `s36`, while length-capped outputs dropped from `121.33` to `112.33`

Links: [Hugging Face Space writeup](https://huggingface.co/spaces/lukas-slif/rl-as-pathfinding-decompilation), [WRITEUP.md](WRITEUP.md), [s36 checkpoint](https://huggingface.co/lukas-slif/muse-glimmer-30b-decompilation-grpo-s36), [training dataset](https://huggingface.co/datasets/lukas-slif/x86-64-decompilation-grpo-train), [held-out dataset](https://huggingface.co/datasets/lukas-slif/heldout-x86-64-decompilation-v1) and recorded artifacts under `competition/artifacts/decompilation/`.

## How to reproduce

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True python scripts/training/grpo/offline.py \
  competition/decompilation/muse-glimmer-30b-decompilation-offline-grpo-lora.yaml

python competition/decompilation/pilot.py evaluate --suite heldout --first-c-block \
  --temperature 1 --max-tokens 16384 \
  --endpoint "${PILOT_ENDPOINT:-http://localhost:8000/v1}" \
  --model "${PILOT_MODEL:-meta-models/Muse-Glimmer-30B}" \
  --seed "${PILOT_SEED:-42}" --save-answers "$(mktemp -d)/answers.jsonl"
```

## Reuse and limitations

Our StableReinforce trainer is our own adaptation inspired by Thinking Machines' non-public [StableReinforce](https://tinker-docs.thinkingmachines.ai/tinker/losses/stable-reinforce/), combining a batch-centered `r=1` baseline, Dr.GRPO normalization and Score-Centered Masked Importance Sampling from our team's SimplePT work. Suites cover synthetic single-function freestanding C11 programs checked on boundary plus 64 seeded inputs. About one third of `heldout-v1` prompts still hit the 16,384-token cap, at `121.33` base and `112.33` `s36`, and `s36` trails base slightly on `gcc-O0` and Stage 5, `21.67` vs `23.33`. The checkpoint, datasets and Space writeup are staged privately on Hugging Face; publishing them, posting on X and pushing to the public fork remain before cutoff.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
