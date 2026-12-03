# Function-level x86-64 decompilation

The development pilot for `ft-inkling` targets `thinkingmachines/Inkling-2-Mini`. Team lead: @lms21a. Work is on the private branch `codex/decompilation-pilot`. The public submission is pending.

## Evaluation

The pilot gives the model a C signature and the Intel-syntax disassembly of a single function. GCC compiles each of the 24 original functions at `-O0` and `-O2`. Each of the 48 prompts contains one disassembly. The grader links the exact object shown in each prompt and runs it on the same inputs as the recovered C. It compares return values and the full backing buffer, including bytes outside the logical output. The score counts functions that pass every case at both levels. The report also gives individual verdicts and pass counts by level.

Run the pilot from the checkout root on x86-64 Linux with Python 3.12, GCC, GNU binutils, static glibc, util-linux, libseccomp and Bubblewrap with user namespaces enabled. To score a model served on a local OpenAI-compatible endpoint, choose a new path for the saved answers.

```bash
python competition/decompilation/pilot.py evaluate --endpoint http://localhost:8000/v1 \
  --model thinkingmachines/Inkling-2-Mini --seed 42 --save-answers /tmp/pilot-answers.jsonl
```

To use another inference tool, export the prompts, then save one JSON object per line with the prompt's `id`, its `prompt_sha256` and the model's first response as `answer`. Use the same compiler and binutils versions for export and grading. Missing answers count as failures.

```bash
python competition/decompilation/pilot.py prompts > /tmp/pilot-prompts.jsonl
python competition/decompilation/pilot.py grade --answers /tmp/pilot-answers.jsonl --seed 42
```

## Scope

The C functions and their test cases were written for this pilot. Each function has fixed boundary cases and 64 seeded inputs. Byte arrays range from 0 to 64 bytes. A pass means the outputs agreed on those inputs. They are public development fixtures once released. Final scoring needs fresh functions held out from training and development, with every compiler variant of a source in the same split. Base and trained model scores are pending.

## Acknowledgment

- Rules read and accepted by: @lms21a, 2026-12-01
