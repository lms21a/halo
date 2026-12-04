---
pretty_name: GCC decompilation SFT pilot with GLM-5.4 teacher traces
language:
- en
tags:
- code
- decompilation
- synthetic
- white-circle-halo-competition
size_categories:
- n<1K
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.parquet
  - split: validation
    path: data/validation.parquet
---

# GCC decompilation SFT pilot with GLM-5.4 teacher traces

This dataset was built for the White Circle Halo Competition. The training split contains 467 accepted GLM-5.4 traces. Each user supplies a C signature and Intel-syntax disassembly of a synthetic Linux x86-64 function. The assistant reasons about the instructions and returns a C11 implementation.

| Split | Source functions | Rows | Assistant target |
|---|---:|---:|---|
| Train | 180 | 467 | Teacher reasoning and the C definition that passed execution grading |
| Validation | 20 | 60 | Verified original C definition |

Each source belongs to one split. GCC 11.3.0 compiled each function at `-O0`, `-O2` and `-O3`. Within a training function, identical prompts share a row, with all matching profiles in `matching_variants`. Validation keeps all three profiles. Both splits use GCC throughout, reserving Clang for the separate frozen evaluation.

## Messages and provenance

Each row has one user message and one assistant message. Training rows store the teacher's returned reasoning in `messages[1].reasoning_content` and the extracted, graded C in `messages[1].content`. For user messages and validation targets, `reasoning_content` is null. Send only `messages[0].content` to a model when scoring validation. Check the student model's chat template to confirm which message fields reach the training tokens.

The row metadata records source and prompt hashes, lineage, representative and matching compiler variants, stage, topic and skills. The `target_origin` field distinguishes `nebius_teacher_completion` from `verified_reference_c`. Training rows include the accepted delivery's `max_tokens`, `output_tokens` and `reasoning_tokens`. Those fields are null for validation.

## How the traces were selected

Nebius Token Factory served `zai-org/GLM-5.4` at temperature 1.0. Every request was a single turn without tools. A response qualified when it finished with `stop`, contained provider-returned reasoning and an extracted C definition, and passed the grader. The grader compared the return value and all 80 bytes of backing storage against the original GCC object on boundary cases and 64 seeded inputs per prompt (seed 42). The execution check covers the final C on those inputs. The reasoning text was retained as returned.

| Generation round | Output cap | Delivered responses | Newly accepted prompts |
|---|---:|---:|---:|
| First attempt on every unique training prompt | 16,384 | 467 | 400 |
| Retry of the 63 responses that hit the cap | 65,536 | 63 | 63 |
| Retry of the four remaining prompts | 65,536 | 5 | 4 |

The first-attempt pass rate was 400/467 (85.7%). One of the four remaining prompts took two retries. The 535 delivered responses yielded one accepted trace for every training prompt. The teacher received no validation prompts. The collection reports estimate $22.39828548 for delivered responses from reported token usage and published endpoint rates.

## Load the dataset

With Hugging Face Datasets installed, run either form from Python. For a local checkout, read the two Parquet files directly.

```python
from datasets import load_dataset

data = load_dataset("parquet", data_files={
    "train": "data/train.parquet",
    "validation": "data/validation.parquet",
})
```

After publication, set `HF_DATASET_ID` to the published repository ID.

```python
import os
from datasets import load_dataset

data = load_dataset(os.environ["HF_DATASET_ID"])
```

The C sources and compiler-generated prompts come from the competition's GCC SFT pilot. The training transcripts are outputs of GLM-5.4 served by Nebius Token Factory. [Nebius Token Factory model page](https://nebius.com/models/zai-org/GLM-5.4) · [Nebius legal documents](https://docs.nebius.com/legal)
