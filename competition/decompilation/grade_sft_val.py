"""Export prompts and execution-grade answers for the 20 GCC validation functions (60 prompts)."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_sft import MODULES, SEED, VARIANTS, partition
from corpus import cases
from curriculum import grouped_scores
from isolation import CandidateError, link_reference, run_program
from pilot import CALLS, DRIVER, build_prompt, extract_first_c_block, grade_answer, load_answers, write_row


def validation_items():
    specs = [row for module in MODULES for row in module.items()]
    splits = partition(specs)
    return [item for item, _, _ in specs if splits[item.id] == "validation"]


def _grade_one_function(item, predictions, seed, first_c_block):
    with tempfile.TemporaryDirectory(prefix="halo-val-grade-") as tmp:
        folder = Path(tmp)
        vectors = list(cases(item, seed))
        inputs = b"".join(struct.pack("<III", x, y, len(p)) + p for x, y, p in vectors)
        driver = DRIVER.read_text().replace("PILOT_PROTOTYPE", item.signature).replace("PILOT_CALL", CALLS[item.kind])
        previous = None
        prompt_hashes = {}
        results = []
        for variant in VARIANTS:
            row, obj = build_prompt(item, variant, folder)
            key = row["id"]
            prompt_hashes[key] = row["prompt_sha256"]
            if key not in predictions:
                results.append({"id": key, "level": variant, "status": "missing"})
                continue
            if predictions[key]["prompt_sha256"] != row["prompt_sha256"]:
                raise ValueError(f"prompt hash mismatch for {key}; use the same compiler and prompt version")
            answer = predictions[key]["answer"]
            try:
                original = link_reference(obj, driver, folder)
                expected = run_program(original, inputs, folder)
            except CandidateError as exc:
                raise RuntimeError(f"reference failed for {key}: {exc}") from exc
            if not vectors or len(expected) != len(vectors) * 84 or (previous is not None and previous != expected):
                raise RuntimeError(f"invalid or inconsistent reference output for {key}")
            previous = expected
            if first_c_block:
                answer = extract_first_c_block(answer)
            verdict = grade_answer(answer, item, driver, inputs, expected, folder)
            results.append({"id": key, "level": variant, "cases": len(vectors), **verdict})
        return prompt_hashes, results


def export_prompts():
    corpus = validation_items()
    with tempfile.TemporaryDirectory(prefix="halo-val-prompts-") as tmp:
        folder = Path(tmp)
        for item in corpus:
            for variant in VARIANTS:
                row, _ = build_prompt(item, variant, folder)
                write_row(sys.stdout, row)


def grade_validation(answers_path: Path, seed: int, first_c_block: bool, workers: int):
    corpus = validation_items()
    predictions = load_answers(answers_path)
    known = {f"{item.id}-{variant}" for item in corpus for variant in VARIANTS}
    if unknown := predictions.keys() - known:
        raise ValueError(f"unknown validation prediction IDs: {sorted(unknown)}")

    with ThreadPoolExecutor(max_workers=workers) as pool:
        per_fn = list(pool.map(lambda it: _grade_one_function(it, predictions, seed, first_c_block), corpus))

    prompt_hashes = {}
    results = []
    for hashes, fn_results in per_fn:
        prompt_hashes.update(hashes)
        results.extend(fn_results)

    passed = {r["id"] for r in results if r["status"] == "passed"}
    summary = {
        "suite": "sft-validation",
        "first_c_block": first_c_block,
        "case_seed": seed,
        "by_curriculum": grouped_scores(corpus, results, VARIANTS),
        "prompt_hashes": prompt_hashes,
        "disassembler": subprocess.check_output(["objdump", "--version"], text=True).splitlines()[0],
        "compiler": subprocess.check_output(["gcc", "-dumpfullversion"], text=True).strip(),
        "by_level": {
            variant: {"passed": sum(f"{item.id}-{variant}" in passed for item in corpus), "total": len(corpus)}
            for variant in VARIANTS
        },
        "both_levels": {
            "passed": sum(all(f"{item.id}-{v}" in passed for v in ("gcc-O0", "gcc-O2")) for item in corpus),
            "total": len(corpus),
        },
        "gcc_optimized_pair": {
            "passed": sum(all(f"{item.id}-{v}" in passed for v in ("gcc-O2", "gcc-O3")) for item in corpus),
            "total": len(corpus),
        },
        "all_variants": {
            "passed": sum(all(f"{item.id}-{v}" in passed for v in VARIANTS) for item in corpus),
            "total": len(corpus),
        },
        "outcomes": dict(Counter(r["status"] for r in results)),
        "results": results,
    }
    with answers_path.open("rb") as saved:
        summary["answers_sha256"] = hashlib.file_digest(saved, "sha256").hexdigest()
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prompts", help="emit the 60 GCC validation prompts as JSONL")
    grade = commands.add_parser("grade", help="score recorded validation answers")
    grade.add_argument("--answers", type=Path, required=True)
    grade.add_argument("--first-c-block", action="store_true", help="grade the first C fence if present")
    grade.add_argument("--seed", type=int, default=SEED)
    grade.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("validation grading requires x86-64 Linux")
    if args.command == "prompts":
        export_prompts()
    else:
        grade_validation(args.answers, args.seed, args.first_c_block, args.workers)


if __name__ == "__main__":
    main()
