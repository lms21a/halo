# Function-level x86-64 decompilation with Muse-Glimmer-30B LoRA

This project enters `ft-meta` with `meta-models/Muse-Glimmer-30B` (revision `1297fd7dfeac4598948a5d15886968435c81c2b7`), alongside partner tracks `modal`, `nebius` and `openrouter`. Team lead: @lms21a. Work is on the private branch `codex/decompilation-pilot`. The public submission branch is undecided.

## Training

The [LoRA SFT recipe](decompilation/muse-glimmer-30b-decompilation-lora.yaml) trains adapters on the language model's attention and MLP projections over the [GCC-only SFT pilot](decompilation/SFT-DATA.md) (180 training functions, 20 validation functions). GLM-5.4 on Nebius Token Factory produced 467 single-turn, execution-graded reasoning traces covering all 180 training functions (`$22.40` estimated total across the [initial run](artifacts/decompilation/glm54-sft-train.json), [64k cap recovery](artifacts/decompilation/glm54-sft-train-64k.json) and [final four prompts](artifacts/decompilation/glm54-sft-train-final.json)). Under `muse-glimmer-reasoning-effort.jinja` and Halo's `<|eom|>` completion masking, both `to=self` reasoning and `to=user` C receive loss. At `max_length: 32768` on 2x B200 (`context_parallel_size: 2`), 459 of 467 training rows (98.3%) fit; 8 `gcc-O3` rows exceed the limit. [modal_train_sft.py](decompilation/modal_train_sft.py) mounts this `competition`-branch checkout onto `halo:blackwell-1.3.0` on Modal.

```bash
PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node=2 \
  scripts/training/sft.py competition/decompilation/muse-glimmer-30b-decompilation-lora.yaml
```

## Evaluation

The [development curriculum](decompilation/CURRICULUM.md) holds 100 functions (200 GCC `-O0`/`-O2` prompts) across four stages, ten topics and seventeen skills. The frozen held-out suite (`--suite heldout`) reserves 80 fresh functions across four compiler columns: GCC `-O0`, `-O2`, `-O3` and Clang `-O2` (320 prompts; stages 1 to 5 hold 3, 7, 14, 27 and 29 functions). The grader links the original object against a static C driver in a Bubblewrap + seccomp sandbox and checks the return value and full backing buffer on boundary and seeded inputs (`seed: 42`). The primary score requires both GCC `-O0` and GCC `-O2` to pass after first-C-block extraction; Clang `-O2` measures cross-compiler transfer after GCC-only training.

```bash
python competition/decompilation/pilot.py evaluate --suite heldout --first-c-block \
  --temperature 1 --max-tokens 16384 \
  --endpoint "${PILOT_ENDPOINT:-http://localhost:8000/v1}" \
  --model "${PILOT_MODEL:-meta-models/Muse-Glimmer-30B}" \
  --seed "${PILOT_SEED:-42}" --save-answers "$(mktemp -d)/answers.jsonl"
```

## Status and limits

The [frozen Glimmer baseline](artifacts/decompilation/heldout-v1-glimmer.json) (OpenRouter, `$3.19`), [Glimmer curriculum results](artifacts/decompilation/glimmer-curriculum-16k.json), [OpenRouter comparison](artifacts/decompilation/hard-openrouter.json) and [Inkling output-cap comparison](artifacts/decompilation/inkling-hard-64k.json) are recorded. Student LoRA training on Modal and paired 3-seed base/trained evaluations are pending.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
