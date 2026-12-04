# Decompilation curriculum

Each question asks the model to recover one C function from its Linux x86-64 signature and disassembly. The 100 functions produce 200 independent prompts across GCC `-O0` and `-O2`. The full curriculum includes the 24 pilot functions, the 24 hard functions and 52 additions. Use `--suite expansion` to collect only the 104 new responses when a model already has answers for both earlier suites.

## What the stages measure

| Stage | Functions | What the model has to recover | Example |
|---|---:|---|---|
| 1 · Primitives | 13 | A local representation, decision or arithmetic rule | Decode an 11-bit sign-magnitude field, including negative zero. |
| 2 · Scans and transforms | 31 | A traversal, a local rewrite or a small arithmetic procedure | Normalize CR, LF and CRLF in place and return the new length. |
| 3 · Interacting rules | 31 | Several rules that affect one another within a function | Combine adjacent timestamped readings, cap their sum and preserve the writes made before a malformed record. |
| 4 · Composed algorithms | 25 | Multiple passes, dependent subproblems or a search with a selection rule | Choose nonadjacent values for the maximum score and mark the selected values in the buffer, including when several choices tie. |

Stages describe the work the source requires. A stage's measured difficulty can differ by model and optimization level. The model receives the signature and assembly only. Names, stage labels, topic labels, skill tags and test cases stay in the evaluator.

Each question belongs to one topic. Numeric functions (16), records (15), sequences (15) and representation (11) have the largest pools. The others cover state machines (9), text (9), signal processing (7), optimization algorithms (7), ordering (6) and grids (5).

Each question also has two to four skill tags. Use them to compare a mechanism across topics. For example, `tie-breaking` covers rounding decisions, ordering equal elements and choosing between optimal solutions. A question can contribute to several skill totals.

## Inspect and score a slice

Export the inventory as CSV, or inspect just the functions that both break ties and modify the caller's buffer.

```bash
python competition/decompilation/pilot.py catalog > /tmp/decompilation-catalog.csv
python competition/decompilation/pilot.py catalog --skill tie-breaking --skill buffer-writes
```

The same filters work for prompt export, model evaluation and grading. This example uses the earlier Glimmer comparison settings for the new questions, temperature 1.0 and a 16,384-token output cap. The evaluator reads the OpenRouter key from `OPENROUTER_API_KEY`. Each run needs a fresh answer path. For an Inkling run, use `thinkingmachines/inkling-2-mini` and a separate output path.

```bash
python competition/decompilation/pilot.py evaluate --suite expansion \
  --endpoint https://openrouter.ai/api/v1 --model meta/muse-glimmer-30b \
  --temperature 1.0 --max-tokens 16384 --seed 42 \
  --save-answers /tmp/glimmer-expansion.jsonl > /tmp/glimmer-expansion-score.json
```

Use `--suite curriculum` to collect a full baseline under one generation configuration. When replaying existing answers from the same model and settings, concatenate the pilot, hard and expansion answer JSONL files and grade the combined file. A stage filter scores both optimization levels for each selected function.

```bash
python competition/decompilation/pilot.py grade --suite curriculum --stage 3 \
  --answers /tmp/glimmer-curriculum.jsonl > /tmp/glimmer-stage-3-score.json
```

The grader checks the return and all 80 bytes of backing storage on handpicked cases and 64 seeded cases per function. In the report, `by_level` shows each optimization level separately. `both_levels` counts a function once when both variants pass every case. Under `by_curriculum`, each stage, topic and skill reports the number of functions, answered variants, passes per level and paired passes. Missing answers count in the denominator. Keep the compiler, case seed and answer extraction mode fixed when comparing models.

Treat the pool as development data. Reserve fresh functions for final evaluation and keep both variants of every source in the same split.

## Frozen held-out evaluation

`--suite heldout` contains 80 separate source functions. Stages 1 through 5 contain 3, 7, 14, 27 and 29 functions respectively. The first ten form a regression floor. Stage 5 requires coupled phases such as computing a cost table and reconstructing a choice, choosing the least-cost order to merge rehearsal segments, or using a derived grid to select a path. A function and all its cases and compiler variants belong to one split.

Each held-out function has four columns. GCC at `-O0` provides the historical comparison point. GCC at `-O2` and `-O3` and Clang at `-O2` use their normal vectorization and loop optimizations for baseline x86-64. All four use freestanding C11 and disable jump tables. A prompt includes the function and any local read-only bytes at their resolved addresses. The grader links the same instruction and constant bytes into its test driver. An external call, writable static storage or unsupported relocation fails the build.

The primary measure is the share of functions whose first C block passes at both GCC `-O0` and GCC `-O2` (`both_levels`). The 25–40% base-model range is a design target set before inference. The report also gives each compiler column, both optimized GCC columns (`gcc_optimized_pair`) and all four columns (`all_variants`). Keep optimization level fixed when comparing GCC and Clang. Compare base and trained scores on the same frozen Clang prompts to measure transfer after GCC-only post-training.

Export or score from x86-64 Linux with GCC, Clang and GNU binutils on PATH. The [freeze record](../artifacts/decompilation/heldout-v1-freeze.json) identifies the exact toolchain, source, case and prompt hashes for this baseline.

```bash
python competition/decompilation/pilot.py catalog --suite heldout
python competition/decompilation/pilot.py prompts --suite heldout --variant clang-O2 > /tmp/clang-heldout.jsonl
python competition/decompilation/pilot.py grade --suite heldout --first-c-block --seed 42 \
  --answers /tmp/heldout-answers.jsonl
```

Use independently generated functions compiled by GCC for post-training. Reserve every held-out source, its near duplicates, prompts, model responses and grader feedback for evaluation. A new compiler column in the base model measures compiler sensitivity. A transfer result requires a GCC-only trained checkpoint scored on the same Clang column.

The [SFT build plan](SFT-DATA.md) assigns independent source functions to GCC training and validation.

To prepare the Hugging Face release, run the exporter from the checkout root with a new local destination. It writes the frozen test split, reference C, dataset card, compiler and case hashes, Glimmer baseline and offline grader. With the original prompt JSONL available, append `--prompts /path/to/heldout-prompts.jsonl` to reuse and verify those bytes. Otherwise it rebuilds all prompts with the frozen toolchain.

```bash
python3.12 competition/decompilation/export_hf_eval.py /tmp/heldout-decompilation-v1
```
