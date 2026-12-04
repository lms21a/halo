# GCC-only decompilation SFT

The first proposed build contains 200 new C functions. It gives us a way to check the source generator, data quality and training format before scaling to 1,000. All counts below are authoring targets. The [build sheet](sft-partition.csv) assigns train and validation slots to each topic and stage.

| Stage | What to author | Train | Validation |
|---|---|---:|---:|
| 1 | A single representation or arithmetic rule | 9 | 1 |
| 2 | A bounded scan or local transformation | 18 | 2 |
| 3 | Interacting rules, state transitions and partial writes | 45 | 5 |
| 4 | Nested searches, indirect lookups, recurrence and ties | 63 | 7 |
| 5 | Coupled passes, selection and reconstruction with observable results | 45 | 5 |
| **Total sources** | | **180** | **20** |

## What to build

| Authoring work | First-batch sources | Coverage |
|---|---:|---|
| Optimization (34), ordering (20) | 54 | Vary the objective and tie rule independently. Include inputs where equal scores produce different output buffers. |
| Grids (28), signal (12) | 40 | Combine local and whole-array operations. Exercise borders, incomplete rows, and scalar tails of vectorizable loops. |
| Records (28), state machines (20) | 48 | Mix validation, state updates and writes. Specify the error result and which earlier writes survive. |
| Sequences (24), text (8) | 32 | Include variable-length traversal, repeated elements, indirect reads and early exits. |
| Numeric (16), representation (10) | 26 | Cover signedness, byte order, saturation and rounding at exact boundaries. |

Assign each function one primary topic, one stage and two to four existing skill tags. Use the development results to set broad coverage priorities. The 100 development functions and all 80 frozen functions, their variants, solutions, answer traces and grade feedback stay outside SFT generation. Authors work from a fresh behavioral specification and an ABI. A separate overlap review can access the evaluation corpus.

## Split before compiling

1. Register a stable source ID and a lineage ID for the algorithm and its generator template. Give each lineage a primary topic and stage for allocation. Assign the whole lineage to a split before generating compiler variants, even if a later relative carries different tags. Within a cell, sort independent lineage IDs by SHA-256 of `decomp-sft-v1/<lineage_id>` and assign validation slots first. Record the assignments in a versioned manifest. Keep existing assignments when extending the corpus.
2. Start with one independently specified behavior per slot. Group parameter changes, renamed implementations, equivalent rewrites and template siblings under the same lineage. Check normalized C tokens across splits and against the 180 reserved sources, then review near matches for algorithm and output-contract overlap. Replace an overlapping design with a fresh lineage in the same cell. Also check for identical model-facing prompts across train and validation.
3. Compile each accepted source with the held-out builder's GCC `-O0`, `-O2` and `-O3` profiles. Keep the compiler version and flags in the manifest. The first batch has up to **540 train prompts and 60 validation prompts**. When two levels yield the same prompt and target for a source, keep one SFT example and record both levels. Retain level identities for validation reporting. Quotas count sources so a compiler emitting extra distinct rows cannot fill an authoring slot.
4. Use GCC validation for checkpoint selection. Freeze the checkpoint and generation settings before scoring the held-out GCC and Clang columns. Compare base and trained results on the same Clang `-O2` prompts. Clang stays out of SFT training, validation, teacher generation and checkpoint selection.

## What qualifies as one training example

The user message uses the same plain signature-and-disassembly format as the evaluator, including local constant bytes when referenced. The assistant message is a complete, readable C11 definition of `f`. The source author supplies that answer. Keep stage, topic, tags, lineage, compiler flags, source hash, prompt hash and case seed in provenance fields outside the conversation.

Run the C reference against independent expected outputs on boundary cases, including full backing-buffer effects for mutating functions. Compare the three compiled binaries on those cases and on seeded inputs. Check that the target C passes the normal sandbox grader. Reject unresolved external references and review any divergence before emitting the row.

Publish SFT as a separate Hugging Face dataset with explicit `train` and `validation` splits. Each row stores two `role`/`content` objects in `messages`. In Halo, set `conversation_field: messages` and `train_on_completions_only: true`. Omit `test_size` to preserve the authored split. Use the chosen model's chat template and verify that tokenization retains the whole C definition and that assistant tokens receive loss. Track rows that exceed the sequence budget by stage and compiler. Packing and preprocessing can be chosen after measuring token lengths.

After a pilot run, use GCC validation and coverage counts to decide which families to expand. A fivefold build at the proposed mix would total 900 training and 100 validation sources, including the pilot. Add new behavioral specifications when scaling.

## Build the verified pilot

The 200 source functions and independent witnesses live in the `sft_*.py` modules. Run the builder on x86-64 Linux with the grader's GCC, binutils and sandbox dependencies. Choose a fresh local destination.

```bash
python3.12 competition/decompilation/build_sft.py /tmp/gcc-decompilation-sft-v1
```

The output includes the dataset card, JSONL splits, a source manifest, build counts and a normalized-token overlap report. Each row labels the assistant target as verified reference C. The teacher probes and provider traces are separate artifacts, so they cannot be mistaken for the reference-supervised pilot.

## Package the graded teacher traces

The teacher dataset pairs GLM-5.4 reasoning and execution-graded C for training with the original GCC reference C for validation. With PyArrow installed, run the exporter from the checkout root using the verified pilot directory, the final accepted JSONL and a fresh output path.

```bash
python competition/decompilation/export_hf_teacher.py /tmp/gcc-decompilation-sft-v1 /path/to/combined-passed-sft.jsonl /tmp/gcc-decompilation-glm54-sft-v1
```

The output is a Hugging Face dataset repository folder with a dataset card, two Parquet splits and SHA-256 checksums. Load it locally with `datasets.load_dataset("/tmp/gcc-decompilation-glm54-sft-v1")`.
