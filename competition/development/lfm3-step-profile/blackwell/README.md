# LFM3 on a single RTX PRO 6000 Blackwell

[Summary CSV](summary.csv) · [All launches and checks](records.tar.xz) · [Writeup and command](../../../WRITEUP.md#reproduction) · [Largest batches that fit stock Halo](../../lfm3-nvfp4/base-capacity.json)

The CSV lists median tokens per second, peak allocated GiB and the mean loss over updates 2–10. A missing comparison means at least one side ran out of memory in every launch. No speedup or loss comparison is assigned to those rows. All seven paired results cleared the timing noise band. The geometric mean of their throughput ratios is 3.12969×.

Each point used a dedicated GPU for both versions. The six jobs split eleven points across GPUs. Each job finished within 30 minutes. Job durations include setup and teardown. Hugging Face Jobs reported a combined running time of 3,160 seconds. The separate reproduction and GPU checks used another 283 seconds.

## Reading the archive

Extract with `tar -xJf records.tar.xz -C /path/to/empty/directory`. Look up the job folder in the CSV and open `<job>/<length>x<batch>/comparison.json`. It lists document lengths, source hashes, configurations, individual measurements and checks. The point directory holds the training logs for each launch and the recorder output for each successful launch. An unsuccessful launch retains its out-of-memory traceback. The job log omits the base64 transport lines. The extracted files came from the payloads after SHA-256 verification.

For each point, `worker.py` fetched stock Halo at `2e91de0e3aab1387d608845ecc3ec119c7924775`, applied the source diff from `a7cf029a534e15cd9542bf7b8a0acb3471c00fb5` and verified the Git tree IDs in `source.json`. This is why the comparison records identify the candidate as a modified checkout of the base. The driver exported the unmodified base separately and packed the data once. Its scope string describes one invocation. The CSV covers all eleven invocations.

## Independent checks

The `clean-replay` job used `replay.py` to test the manifest command with the environment switch added after the sweep. Its source identifier is a Git tree. The job created separate clean clones and separate download caches, ran the same command on each and checked the trees remained clean. The command SHA-256 is `a267f88f362ca6a61d0345b4e897a3a7f4306b3944b89f3d25d049c730a77f14`. Both recordings matched the 8K sweep on token and layout digests, parameter counts and optimizer steps. These two cold launches are separate from the three-repeat medians. Both the GPU precision tests and the SFT training and export tests passed.

The `verify-cpu` log preserves the broader configuration run before formatting. It reported invalid numeric options accepted by the existing LFM3 arguments, example recipe checks and a missing local model cache. We stopped its duplicate conventions run. The `final-cpu` log covers the formatted source, Ruff and the focused benchmark, SFT configuration and workspace tests.

Ruff and all 295 focused CPU tests passed. The conventions suite passed 765 tests, skipped four and failed the GPT-OSS routing check. [Earlier validation](../iteration/mlp-32k/#repeated-trainer-comparisons) recorded this same test failing on stock Halo. We stopped the redundant stock rerun after the candidate completed.
