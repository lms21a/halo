---
pretty_name: Held-out x86-64 C Decompilation v1
language:
- en
tags:
- code
- decompilation
- evaluation
- white-circle-halo-competition
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: test
    path: data/test.jsonl
---

# Held-out x86-64 C decompilation v1

This dataset measures whether a model can recover a working C11 function from a signature and Intel-syntax disassembly. It was built for the White Circle Halo Competition. The test split contains 80 original, synthetic functions for Linux x86-64 System V. Each function appears four times, compiled with GCC at `-O0`, `-O2`, and `-O3`, and with Clang at `-O2`. The 320 rows include any local read-only constants the function needs.

## Read the test split

From the dataset root, read the JSONL file with Hugging Face Datasets.

```python
from datasets import load_dataset

rows = load_dataset("json", data_files={"test": "data/test.jsonl"}, split="test")
assert len(rows) == 320
print(rows[0]["id"], rows[0]["prompt"])
```

| Columns | Contents |
|---|---|
| `id`, `function_id`, `function_name` | Prompt ID, shared source ID and descriptive name |
| `variant`, `compiler`, `optimization` | Compiler column, compiler family and optimization level |
| `stage`, `topic`, `skills`, `abi` | Intended difficulty (1–5), task family, skill tags and argument pattern (`scalar`, `read` or `write`) |
| `prompt`, `prompt_sha256` | Model input and its SHA-256 digest |
| `reference_c`, `source_sha256`, `case_sha256` | Original C definition, source digest and digest of the ordered test inputs at seed 42 |

Send only `prompt` to the model. Keep all variants of a source, its reference C, generated answers, grader feedback and near duplicates out of training and checkpoint selection. To measure transfer after GCC-only training, compare the base and trained checkpoints on the same frozen Clang column.

The five stages contain 3, 7, 14, 27 and 29 functions respectively. The first ten check for regressions on primitives and short transforms. The remaining 70 cover interacting rules, composed algorithms and multi-pass selection or reconstruction. Examples include clearing a deferred ledger and finding a minimum-cost merge order. Topics, skills and stage labels are available for analysis after scoring.

## Grade a model

Collect one first response per row. Save a JSON line per response in `answers.jsonl` with the row's `id`, its `prompt_sha256` and the model's visible response as the string `answer`. Use Python 3.12 on x86-64 Linux with GCC 11.3.0, Clang 15.0.7 and GNU binutils 2.38 to reproduce the frozen prompts. The execution sandbox also requires static glibc, util-linux, libseccomp and Bubblewrap with user namespaces enabled. The freeze record gives exact toolchain build strings and hashes for all sources, cases and prompts. [Freeze record](metadata/heldout-v1-freeze.json)

```bash
python3.12 evaluator/pilot.py grade --suite heldout --first-c-block \
  --seed 42 --answers answers.jsonl > score.json
```

The grader extracts the first fenced C block if present and otherwise grades the response. A variant passes if its return value and all 80 bytes of backing storage agree with the original binary on every boundary case and 64 seeded cases. Missing answers remain in the denominator. This checks behavior on the tested inputs. The dataset covers isolated functions with scalar or bounded byte-array inputs.

The primary metric, `both_levels`, counts a function when both its GCC `-O0` and GCC `-O2` variants pass. The report also gives `gcc_optimized_pair` for GCC `-O2` and `-O3`, and `all_variants` for all four columns. To grade complete responses, omit `--first-c-block`. The bundled evaluator includes its code license. [Evaluator license](evaluator/LICENSE)

## Frozen Glimmer baseline

The source, cases and prompts were frozen at commit `610e6065788c6c50d4cd394d893d632b80a399ae` before inference. OpenRouter served `meta/muse-glimmer-30b` at temperature 1.0 and a 16,384-token output cap. The 320 responses cost $3.185388455 in total. Of these, 48 reached the output cap and were graded as received. [Baseline results](metadata/heldout-v1-glimmer.json)

| Score | First C block | Complete response |
|---|---:|---:|
| GCC `-O0` | 54/80 | 46/80 |
| GCC `-O2` | 32/80 | 24/80 |
| GCC `-O3` | 30/80 | 20/80 |
| Clang `-O2` | 24/80 | 13/80 |
| Both GCC `-O0` and `-O2` | **26/80 (32.5%)** | **16/80 (20%)** |
| Both GCC `-O2` and `-O3` | 21/80 | 10/80 |
| All four variants | 12/80 | 3/80 |
