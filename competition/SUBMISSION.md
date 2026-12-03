# Function-level x86-64 decompilation

The development evaluator for `ft-inkling` targets `thinkingmachines/Inkling-2-Mini`. Team lead: @lms21a. Work is on the private branch `codex/decompilation-pilot`. The public submission is pending.

## Evaluation

The [development curriculum](decompilation/CURRICULUM.md) contains 100 functions across four stages, ten topics and seventeen skills. Each function produces two prompts, one at `-O0` and one at `-O2`. The model sees a C signature and Intel-syntax disassembly. The full pool includes the 24 pilot functions, the 24 hard functions and 52 new ones.

The grader links the object shown in the prompt and compares its return value and full backing buffer with those produced by the recovered C. Each function has boundary cases and 64 seeded inputs. Arrays range from 0 to 64 bytes. A function passes when every tested input agrees at both optimization levels.

On x86-64 Linux the grader uses Python 3.12, GCC, GNU binutils, static glibc, util-linux, libseccomp and Bubblewrap with user namespaces enabled. From the checkout root, the following command saves one answer per prompt and scores the complete responses. Set `OPENROUTER_API_KEY` in the environment and choose a new path for each run.

```bash
python competition/decompilation/pilot.py evaluate --suite curriculum --endpoint https://openrouter.ai/api/v1 \
  --model thinkingmachines/inkling-2-mini --temperature 1 --max-tokens 16384 \
  --seed 42 --save-answers /tmp/inkling-curriculum.jsonl
```

To see how prose outside the code affects the score, replay the same answers with `--first-c-block`. It takes the first fenced block labeled C when present. Plain C goes through the same grader.

```bash
python competition/decompilation/pilot.py grade --suite curriculum --first-c-block \
  --seed 42 --answers /tmp/inkling-curriculum.jsonl
```

For another inference tool, export prompts with `python competition/decompilation/pilot.py prompts --suite curriculum`. Save each first response as a JSON line with `id`, `prompt_sha256` and `answer`. Use the same compiler and binutils versions for export and grading.

## Scope

The [OpenRouter comparison](artifacts/decompilation/hard-openrouter.json) records each base model's pass counts, per-prompt verdicts, truncations and cost. The [Inkling output-cap comparison](artifacts/decompilation/inkling-hard-64k.json) includes reasoning-token usage and paired execution results. The [Glimmer curriculum results](artifacts/decompilation/glimmer-curriculum-16k.json) cover the full development pool and give the cost of the expansion separately. Final scoring needs fresh functions held out from training and development, with every compiler variant of a source in the same split. Training and final model measurements are pending.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
