---
pretty_name: GCC decompilation SFT pilot, reference C
language:
- en
tags:
- code
- decompilation
- white-circle-halo-competition
configs:
- config_name: default
  data_files:
  - split: train
    path: data/train.jsonl
  - split: validation
    path: data/validation.jsonl
---

# GCC decompilation SFT pilot

This source-supervised corpus was built for the White Circle Halo Competition. It contains 180 training functions and 20 validation functions in ten topics and five stages. A user gives the signature and disassembly of a synthetic Linux x86-64 function. The assistant target is the verified reference C11 definition. Each example contains one user message and one assistant message, with provenance fields outside the conversation. The target origin is `verified_reference_c`. Teacher responses belong in a separately labeled collection.

Every function is compiled with GCC at `-O0`, `-O2` and `-O3`. All variants of a source share a split. Identical prompts within a training source produce one row, with each matching compiler profile listed in `matching_variants`. Validation retains all three columns for separate scoring. Model inputs include local read-only constants when the instructions reference them.

The builder checks a hand-calculated output for each function, compares return values and the entire backing buffer over boundary and seeded inputs across all three binaries, and grades the target C against those outputs. These are finite execution tests. The source manifest records the seed-dependent case count and the source and prompt hashes. The overlap report records the nearest previously scanned function by normalized seven-token shingle similarity. This aids review of related implementations. The 100 development functions and 80 frozen test functions are reserved separately. All prompts in the training and validation splits use GCC, so the frozen Clang column can measure transfer.

Load the complete directory with Hugging Face Datasets. For Halo SFT, use the `messages` conversation field, completion-only loss, and the authored splits. Record the chosen model's sequence budget and verify that the entire assistant definition survives tokenization.
