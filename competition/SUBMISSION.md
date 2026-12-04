# Function-level x86-64 decompilation

The development evaluator for `ft-inkling` targets `thinkingmachines/Inkling-2-Mini`. Team lead: @lms21a. Work is on the private branch `codex/decompilation-pilot`. The public submission is pending.

## Evaluation

The [development curriculum](decompilation/CURRICULUM.md) contains 100 functions across four stages, ten topics and seventeen skills. Each function produces two prompts, one at `-O0` and one at `-O2`. The model sees a C signature and Intel-syntax disassembly. The full pool includes the 24 pilot functions, the 24 hard functions and 52 new ones.

The grader links the object shown in the prompt and compares its return value and full backing buffer with those produced by the recovered C. Each function has boundary cases and 64 seeded inputs. Arrays range from 0 to 64 bytes. A function passes when every tested input agrees at both optimization levels.

The held-out suite reserves 80 fresh functions and adds GCC `-O3` and Clang `-O2`. Its primary score requires both GCC `-O0` and GCC `-O2` to pass after first-C-block extraction.

On x86-64 Linux the grader uses Python 3.12, GCC, Clang, GNU binutils, static glibc, util-linux, libseccomp and Bubblewrap with user namespaces enabled. From the checkout root, the following command saves one answer per prompt and scores the first C block or the plain C response. Set `OPENROUTER_API_KEY` in the environment and choose a new path for each run.

```bash
python competition/decompilation/pilot.py evaluate --suite heldout --first-c-block --endpoint https://openrouter.ai/api/v1 \
  --model thinkingmachines/inkling-2-mini --temperature 1 --max-tokens 16384 \
  --seed 42 --save-answers /tmp/inkling-heldout.jsonl
```

To measure complete-response correctness, replay the same answers without code-block extraction.

```bash
python competition/decompilation/pilot.py grade --suite heldout \
  --seed 42 --answers /tmp/inkling-heldout.jsonl
```

For another inference tool, export prompts with `python competition/decompilation/pilot.py prompts --suite heldout`. Save each first response as a JSON line with `id`, `prompt_sha256` and `answer`. Use the same compiler and binutils versions for export and grading.

## Scope

The [OpenRouter comparison](artifacts/decompilation/hard-openrouter.json) records each base model's pass counts, per-prompt verdicts, truncations and cost. The [Inkling output-cap comparison](artifacts/decompilation/inkling-hard-64k.json) includes reasoning-token usage and paired execution results. The [Glimmer curriculum results](artifacts/decompilation/glimmer-curriculum-16k.json) cover the full development pool and give the cost of the expansion separately. The [frozen Glimmer baseline](artifacts/decompilation/heldout-v1-glimmer.json) records each compiler column, paired scores, output cutoffs and cost. All variants of each held-out source are reserved for evaluation. The [GCC-only SFT pilot](decompilation/SFT-DATA.md) contains 180 training functions and 20 validation functions with verified reference C targets. GLM-5.4 on Nebius produced [400 passing traces on the first attempt](artifacts/decompilation/glm54-sft-train.json). Retries recovered [63 truncated answers](artifacts/decompilation/glm54-sft-train-64k.json) and [the remaining four prompts](artifacts/decompilation/glm54-sft-train-final.json). The resulting 467 single-turn, execution-graded training examples cost an estimated $22.40 in total. Student training and evaluation are pending.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
