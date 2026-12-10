#!/usr/bin/env python
"""Verify and export the expanded GCC-only training prompt pool (180 sft-train + rl_pool across 5 GCC profiles).

Strictly excludes:
  - All 80 frozen held-out functions (held_grids, held_records, held_optimization)
  - All 20 GCC validation functions (sft-partition.csv validation split)
  - All 100 curriculum dev functions (pilot 24 + hard 24 + expansion 52)
  - All Clang variants (GCC-only training preserves clean cross-compiler eval transfer)

Verification gates per function:
  1. Freestanding GCC compilation across all 5 profiles (gcc-O0, gcc-O1, gcc-O2, gcc-O3, gcc-Os) via
     ``optimized.compile_variant`` (one self-contained ``f``, no libc calls, no non-PC32 relocations).
  2. Full bwrap + seccomp execution parity across all 5 compiled binaries on boundary + 64 seeded cases
     (catches UB, uninitialized reads, and optimization divergence).
  3. Non-triviality check (at least 3 distinct input->output outcomes; minimum -O2 instruction count).
  4. Zero exact prompt-hash collision against heldout-v1-freeze, curriculum dev, validation, and other train items.
  5. Strict normalized 7-gram Jaccard cap (< 0.30 vs every reserved eval/dev function, < 0.35 vs other train items)
     and zero normalized C token duplicates.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[1]
for _p in (str(REPO_ROOT), str(HERE)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import build_sft  # noqa: E402
import corpus  # noqa: E402
import curriculum  # noqa: E402
import isolation  # noqa: E402
import optimized  # noqa: E402
import pilot  # noqa: E402

GCC_TRAIN_VARIANTS: tuple[str, ...] = ("gcc-O0", "gcc-O1", "gcc-O2", "gcc-O3", "gcc-Os")
SEED = build_sft.SEED
MAX_RESERVED_JACCARD = 0.30
MAX_TRAIN_JACCARD = 0.35
MIN_DISTINCT_OUTCOMES = 3
MIN_O2_INSNS_BY_STAGE = {1: 4, 2: 6, 3: 12, 4: 20, 5: 24}
MAX_PROMPT_CHARS = 24000


def build_gcc_prompt(item: corpus.Item, variant: str, folder: Path) -> tuple[dict[str, str], bytes, int]:
    """Compile ``item`` with a GCC variant (O0/O1/O2/O3/Os) using ``optimized.compile_variant``."""
    assembly, binary = optimized.compile_variant(pilot.HEADERS + item.source, variant, folder)
    prompt = (
        "Recover this Linux x86-64 System V function in C11. Return one complete definition using "
        "the supplied signature. stdint.h and stddef.h are available.\n\n"
        f"{item.signature}\n\nIntel syntax, offsets in hexadecimal:\n{assembly}\n"
    )
    asm_body = assembly.split("\n\nRead-only bytes", 1)[0]
    insn_count = sum(1 for line in asm_body.splitlines() if line.strip())
    return (
        {
            "id": f"{item.id}-{variant}",
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "prompt": prompt,
        },
        binary,
        insn_count,
    )


def _grams(item: corpus.Item) -> tuple[tuple[str, ...], set[tuple[str, ...]]]:
    toks = build_sft.normalized_tokens(item)
    return toks, {toks[i : i + 7] for i in range(max(0, len(toks) - 6))}


def _jaccard(a: set, b: set) -> float:
    return len(a & b) / max(1, len(a | b))


def verify_item(
    item: corpus.Item,
    *,
    variants: tuple[str, ...] = GCC_TRAIN_VARIANTS,
    enforce_nontrivial: bool = True,
) -> tuple[dict[str, Any] | None, str | None]:
    """Compile and bwrap-execute ``item`` across all GCC variants, asserting bit-identical outputs."""
    try:
        if not (2 <= len(set(item.skills)) == len(item.skills) <= 4 and set(item.skills) <= set(curriculum.SKILLS)):
            return None, f"{item.id} {item.name}: invalid skills {item.skills}"
        if item.category not in curriculum.TOPICS:
            return None, f"{item.id} {item.name}: invalid topic {item.category!r}"
        if not item.boundaries:
            return None, f"{item.id} {item.name}: missing boundary cases"
        vectors = list(corpus.cases(item, SEED))
        if any(len(p) > 64 for _, _, p in vectors):
            return None, f"{item.id} {item.name}: boundary payload > 64 bytes"
        inputs = b"".join(struct.pack("<III", x, y, len(p)) + p for x, y, p in vectors)
        driver = (
            pilot.DRIVER.read_text()
            .replace("PILOT_PROTOTYPE", item.signature)
            .replace("PILOT_CALL", pilot.CALLS[item.kind])
        )
        prompts: list[tuple[str, dict[str, str], int]] = []
        observations: bytes | None = None
        o2_insns = 0
        with tempfile.TemporaryDirectory(prefix=f"halo-rl-verify-{item.id}-") as tmp:
            folder = Path(tmp)
            for variant in variants:
                row, obj, insns = build_gcc_prompt(item, variant, folder)
                if len(row["prompt"]) > MAX_PROMPT_CHARS:
                    return None, f"{item.id} {item.name} ({variant}): prompt too long ({len(row['prompt'])} chars)"
                if variant == "gcc-O2":
                    o2_insns = insns
                exe = isolation.link_reference(obj, driver, folder)
                actual = isolation.run_program(exe, inputs, folder)
                if len(actual) != len(vectors) * 84:
                    return None, f"{item.id} {item.name} ({variant}): unexpected output len {len(actual)}"
                if observations is not None and actual != observations:
                    return None, f"{item.id} {item.name}: output mismatch between GCC variants at {variant}"
                observations = actual
                prompts.append((variant, row, insns))
            assert observations is not None
            verdict = pilot.grade_answer(item.source, item, driver, inputs, observations, folder)
            if verdict["status"] != "passed":
                return None, f"{item.id} {item.name}: canonical source failed grade_answer: {verdict}"
        assert observations is not None
        if enforce_nontrivial:
            distinct = len({observations[i * 84 : (i + 1) * 84] for i in range(len(vectors))})
            if distinct < MIN_DISTINCT_OUTCOMES:
                return None, f"{item.id} {item.name}: too few distinct outcomes ({distinct} < {MIN_DISTINCT_OUTCOMES})"
            min_insns = MIN_O2_INSNS_BY_STAGE.get(item.stage, 12)
            if o2_insns < min_insns:
                return (
                    None,
                    f"{item.id} {item.name}: gcc-O2 too small ({o2_insns} < {min_insns} insns for stage {item.stage})",
                )
        return {
            "item": item,
            "prompts": prompts,
            "cases": len(vectors),
            "o2_insns": o2_insns,
        }, None
    except Exception as exc:
        return None, f"{item.id} {item.name}: {exc}"


def audit_overlap(
    rl_items: list[corpus.Item],
    sft_train_items: list[corpus.Item],
    reserved_items: list[corpus.Item],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Check token duplicates and 7-gram Jaccard of ``rl_items`` vs reserved and train corpora."""
    errors: list[str] = []
    report: list[dict[str, Any]] = []

    reserved_grams = [(it.id, _grams(it)) for it in reserved_items]
    train_grams = [(it.id, _grams(it)) for it in sft_train_items]
    seen_tokens: dict[tuple[str, ...], str] = {}
    for ident, (toks, _) in [*reserved_grams, *train_grams]:
        seen_tokens.setdefault(toks, ident)

    seen_ids = {it.id for it in [*reserved_items, *sft_train_items]}
    seen_names = {it.name for it in [*reserved_items, *sft_train_items]}

    accepted_rl: list[tuple[str, tuple[tuple[str, ...], set[tuple[str, ...]]]]] = []
    for item in rl_items:
        if item.id in seen_ids:
            errors.append(f"duplicate id {item.id}")
        if item.name in seen_names:
            errors.append(f"duplicate name {item.id}: {item.name}")
        seen_ids.add(item.id)
        seen_names.add(item.name)

        toks, g = _grams(item)
        if toks in seen_tokens:
            errors.append(f"normalized token duplicate: {item.id} ({item.name}) matches {seen_tokens[toks]}")
        seen_tokens[toks] = item.id

        res_score, res_id = max(((_jaccard(g, og), oid) for oid, (_, og) in reserved_grams), default=(0.0, ""))
        trn_pool = [*train_grams, *accepted_rl]
        trn_score, trn_id = max(((_jaccard(g, og), oid) for oid, (_, og) in trn_pool), default=(0.0, ""))
        accepted_rl.append((item.id, (toks, g)))

        report.append(
            {
                "id": item.id,
                "name": item.name,
                "stage": item.stage,
                "topic": item.category,
                "max_reserved_jaccard": round(res_score, 4),
                "nearest_reserved": res_id,
                "max_train_jaccard": round(trn_score, 4),
                "nearest_train": trn_id,
            }
        )
        if res_score >= MAX_RESERVED_JACCARD:
            errors.append(
                f"reserved overlap too high: {item.id} ({item.name}) vs {res_id} jaccard={res_score:.4f} >= {MAX_RESERVED_JACCARD}"
            )
        if trn_score >= MAX_TRAIN_JACCARD:
            errors.append(
                f"train overlap too high: {item.id} ({item.name}) vs {trn_id} jaccard={trn_score:.4f} >= {MAX_TRAIN_JACCARD}"
            )
    return errors, report


def load_sft_train_and_val() -> tuple[list[corpus.Item], list[corpus.Item]]:
    specs = [row for module in build_sft.MODULES for row in module.items()]
    splits = build_sft.partition(specs)
    train_items = [item for item, _, _ in specs if splits[item.id] == "train"]
    val_items = [item for item, _, _ in specs if splits[item.id] == "validation"]
    return train_items, val_items


def export_pool(out_jsonl: Path, summary_json: Path, *, workers: int = 8, check_only: bool = False) -> int:
    from competition.decompilation.rl_pool import all_items as load_rl_items  # noqa: PLC0415

    sft_train, sft_val = load_sft_train_and_val()
    dev = pilot.suite_items("curriculum")
    held = pilot.suite_items("heldout")
    reserved = [*dev, *held, *sft_val]
    rl_items = load_rl_items()

    sys.stdout.write(
        f"Auditing {len(rl_items)} new rl_pool items + {len(sft_train)} existing sft-train items "
        f"against {len(reserved)} reserved items ({len(held)} heldout, {len(dev)} dev, {len(sft_val)} val)...\n"
    )
    sys.stdout.flush()

    overlap_errors, overlap_rows = audit_overlap(rl_items, sft_train, reserved)

    # Verify all new rl_pool items strictly (compile + bwrap parity + nontriviality)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rl_results = list(pool.map(lambda it: verify_item(it, enforce_nontrivial=True), rl_items))
        sft_results = list(pool.map(lambda it: verify_item(it, enforce_nontrivial=False), sft_train))

    compile_errors = [err for _, err in [*rl_results, *sft_results] if err]

    # Collect reserved prompt hashes so no training prompt ever collides with heldout / dev / val
    frozen = json.loads((HERE.parent / "artifacts/decompilation/heldout-v1-freeze.json").read_text())
    reserved_hashes: dict[str, str] = {
        h: ident for ident, rec in frozen["items"].items() for h in rec["prompt_sha256"].values()
    }
    with tempfile.TemporaryDirectory(prefix="halo-rl-reserved-hashes-") as tmp:
        folder = Path(tmp)
        for item in dev:
            for level in pilot.LEVELS:
                row, _ = pilot.build_prompt(item, level, folder)
                reserved_hashes[row["prompt_sha256"]] = item.id
        for item in sft_val:
            for variant in build_sft.VARIANTS:
                row, _ = pilot.build_prompt(item, variant, folder)
                reserved_hashes[row["prompt_sha256"]] = item.id

    all_errors = [*overlap_errors, *compile_errors]
    if all_errors:
        sys.stderr.write(f"FAILED with {len(all_errors)} error(s):\n")
        for err in all_errors[:50]:
            sys.stderr.write(f"  - {err}\n")
        if len(all_errors) > 50:
            sys.stderr.write(f"  ... and {len(all_errors) - 50} more\n")
        sys.stderr.flush()
        return 1

    # Deduplicate identical assembly across variants of the same function, and check global prompt uniqueness
    emitted_rows: list[dict[str, Any]] = []
    global_hashes: dict[str, str] = dict(reserved_hashes)
    by_origin: Counter[str] = Counter()
    by_stage: Counter[int] = Counter()
    by_topic: Counter[str] = Counter()
    by_variant: Counter[str] = Counter()

    for origin, results in (("sft_train", sft_results), ("rl_pool", rl_results)):
        for res, _ in results:
            assert res is not None
            item: corpus.Item = res["item"]
            seen_for_item: set[str] = set()
            for variant, row, insns in res["prompts"]:
                h = row["prompt_sha256"]
                if h in seen_for_item:
                    continue
                seen_for_item.add(h)
                if h in global_hashes:
                    sys.stderr.write(
                        f"ERROR: prompt hash collision between {item.id}-{variant} and {global_hashes[h]}\n"
                    )
                    sys.stderr.flush()
                    return 1
                global_hashes[h] = f"{item.id}-{variant}"
                emitted_rows.append(
                    {
                        "id": row["id"],
                        "source_id": item.id,
                        "origin": origin,
                        "stage": item.stage,
                        "topic": item.category,
                        "variant": variant,
                        "insns": insns,
                        "prompt_sha256": h,
                        "prompt": row["prompt"],
                    }
                )
                by_origin[origin] += 1
                by_stage[item.stage] += 1
                by_topic[item.category] += 1
                by_variant[variant] += 1

    summary = {
        "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
        "variants": list(GCC_TRAIN_VARIANTS),
        "functions_total": len(sft_train) + len(rl_items),
        "functions_sft_train": len(sft_train),
        "functions_rl_pool": len(rl_items),
        "prompts_total": len(emitted_rows),
        "prompts_by_origin": dict(by_origin),
        "prompts_by_stage": {str(k): v for k, v in sorted(by_stage.items())},
        "prompts_by_topic": dict(sorted(by_topic.items())),
        "prompts_by_variant": dict(sorted(by_variant.items())),
        "max_reserved_jaccard": max((r["max_reserved_jaccard"] for r in overlap_rows), default=0.0),
        "max_train_jaccard": max((r["max_train_jaccard"] for r in overlap_rows), default=0.0),
        "top_reserved_overlaps": sorted(overlap_rows, key=lambda r: -r["max_reserved_jaccard"])[:10],
        "top_train_overlaps": sorted(overlap_rows, key=lambda r: -r["max_train_jaccard"])[:10],
    }

    if not check_only:
        out_jsonl.parent.mkdir(parents=True, exist_ok=True)
        out_jsonl.write_text("".join(json.dumps(r) + "\n" for r in emitted_rows), encoding="utf-8")
        summary["prompts_jsonl_sha256"] = hashlib.sha256(out_jsonl.read_bytes()).hexdigest()
        summary_json.parent.mkdir(parents=True, exist_ok=True)
        summary_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    sys.stdout.write(json.dumps(summary, indent=2) + "\n")
    sys.stdout.flush()
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-jsonl",
        type=Path,
        default=Path("/tmp/rl-train-prompts-v2.jsonl"),
        help="Output JSONL path for expanded GCC-only RL training prompts.",
    )
    parser.add_argument(
        "--summary-json",
        type=Path,
        default=HERE.parent / "artifacts/decompilation/rl-pool-v2-summary.json",
        help="Path to write the verified pool build summary.",
    )
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    return export_pool(args.out_jsonl, args.summary_json, workers=args.workers, check_only=args.check_only)


if __name__ == "__main__":
    raise SystemExit(main())
