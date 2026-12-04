"""Build the 180/20 GCC-only source-supervised pilot and verify its execution targets."""

import argparse
import csv
import hashlib
import json
import re
import struct
import subprocess
import tempfile
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import sft_grids
import sft_numeric
import sft_optimization
import sft_ordering
import sft_records
import sft_representation
import sft_sequences
import sft_signal
import sft_states
import sft_text
from corpus import cases
from curriculum import SKILLS
from pilot import CALLS, DRIVER, LEVELS, build_prompt, grade_answer, link_reference, run_program, suite_items

HERE = Path(__file__).resolve().parent
VARIANTS = ("gcc-O0", "gcc-O2", "gcc-O3")
SEED = 42
SALT = "decomp-sft-v1/"
MODULES = (
    sft_optimization,
    sft_ordering,
    sft_grids,
    sft_records,
    sft_signal,
    sft_sequences,
    sft_states,
    sft_numeric,
    sft_representation,
    sft_text,
)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def partition(specs):
    with (HERE / "sft-partition.csv").open() as source:
        quotas = {
            (r["topic"], int(r["stage"])): (int(r["train_sources"]), int(r["validation_sources"]))
            for r in csv.DictReader(source)
        }
    cells = defaultdict(list)
    ids = set()
    names = set()
    for i, _, _ in specs:
        if (
            i.id in ids
            or i.name in names
            or not (2 <= len(set(i.skills)) == len(i.skills) <= 4 and set(i.skills) <= set(SKILLS))
        ):
            raise ValueError(f"invalid identity or skills for {i.id}: {i.name}, {i.skills}")
        ids.add(i.id)
        names.add(i.name)
        cells[i.category, i.stage].append(i)
    if ids != {f"s{n:03}" for n in range(1, 201)} or cells.keys() != quotas.keys():
        raise ValueError("source inventory differs from the build sheet")
    splits = {}
    for cell, (train, val) in quotas.items():
        if len(cells[cell]) != train + val:
            raise ValueError(f"incorrect source count for {cell}")
        for pos, item in enumerate(sorted(cells[cell], key=lambda i: sha(SALT + i.name))):
            splits[item.id] = "validation" if pos < val else "train"
    return splits


def normalized_tokens(item):
    text = re.sub(r"/\*.*?\*/|//[^\n]*", "", item.body, flags=re.S)
    words = re.findall(
        r"0[xX][\da-fA-F]+[uUlL]*|\d+[uUlL]*|[A-Za-z_]\w*|<<|>>|>=|<=|==|!=|\+\+|--|&&|\|\||[^\s]", text
    )
    keep = set(
        "if else for while do return break continue int unsigned signed long size_t const static int32_t uint32_t uint8_t".split()
    )
    return tuple("v" if w[0].isalpha() and w not in keep else "#" if w[0].isdigit() else w for w in words)


def overlap_report(fresh, reserved):
    prior = []
    seen = {}
    nearest = []
    for item in [*reserved, *fresh]:
        tokens = normalized_tokens(item)
        grams = {tokens[n : n + 7] for n in range(len(tokens) - 6)}
        if item.id.startswith("s"):
            if tokens in seen:
                raise ValueError(f"normalized source duplicate: {item.id} and {seen[tokens]}")
            score, other = max((len(grams & g) / max(1, len(grams | g)), key) for key, g in prior)
            nearest.append({"source_id": item.id, "nearest_id": other, "token_jaccard": round(score, 4)})
        prior.append((item.id, grams))
        seen[tokens] = item.id
    return sorted(nearest, key=lambda row: -row["token_jaccard"])


def build_one(spec):
    item, gold_return, gold_payload = spec
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        vectors = list(cases(item, SEED))
        if not item.boundaries or len(gold_payload) != len(vectors[0][2]) or any(len(p) > 64 for _, _, p in vectors):
            raise ValueError("invalid witness or input size")
        inputs = b"".join(struct.pack("<III", x, y, len(p)) + p for x, y, p in vectors)
        driver = DRIVER.read_text().replace("PILOT_PROTOTYPE", item.signature).replace("PILOT_CALL", CALLS[item.kind])
        witness = struct.pack("<i", gold_return) + b"\xa5" * 8 + gold_payload + b"\xa5" * (72 - len(gold_payload))
        prompts = []
        observations = None
        for variant in VARIANTS:
            row, obj = build_prompt(item, variant, folder)
            actual = run_program(link_reference(obj, driver, folder), inputs, folder)
            if len(actual) != len(vectors) * 84 or actual[:84] != witness:
                raise ValueError(
                    f"invalid witness at {variant}: return={struct.unpack('<i', actual[:4])[0]}, payload={list(actual[12 : 12 + len(gold_payload)])}"
                )
            if observations is not None and observations != actual:
                raise ValueError(f"reference disagrees across compilers at {variant}")
            observations = actual
            prompts.append(row)
        verdict = grade_answer(item.source, item, driver, inputs, observations, folder)
        if verdict["status"] != "passed":
            raise ValueError(f"canonical answer failed: {verdict}")
    return prompts, len(vectors)


def check_spec(spec):
    try:
        return build_one(spec), None
    except (ValueError, RuntimeError, OSError, subprocess.SubprocessError) as exc:
        return None, f"{spec[0].id} {spec[0].name}: {exc}"


def dump(path, obj):
    path.write_text(json.dumps(obj, indent=2) + "\n")


def export(destination, workers):
    if destination.exists():
        raise FileExistsError(destination)
    specs = [row for module in MODULES for row in module.items()]
    splits = partition(specs)
    dev = suite_items("curriculum")
    review = overlap_report([i for i, _, _ in specs], dev + suite_items("heldout"))
    frozen = json.loads((HERE.parent / "artifacts/decompilation/heldout-v1-freeze.json").read_text())
    hashes = {h: ident for ident, r in frozen["items"].items() for h in r["prompt_sha256"].values()}
    with tempfile.TemporaryDirectory() as tmp:
        for item in dev:
            for level in LEVELS:
                prompt, _ = build_prompt(item, level, Path(tmp))
                hashes[prompt["prompt_sha256"]] = item.id
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(check_spec, specs))
    errors = [error for _, error in results if error]
    if errors:
        raise ValueError("\n".join(errors))
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as work:
        release = Path(work) / "dataset"
        data = release / "data"
        data.mkdir(parents=True)
        counts = Counter()
        manifest = []
        rows = defaultdict(list)
        for (item, _, _), ((prompts, ncases), _) in zip(specs, results, strict=True):
            split = splits[item.id]
            counts[split] += 1
            shared = defaultdict(list)
            for variant, p in zip(VARIANTS, prompts, strict=True):
                h = p["prompt_sha256"]
                if hashes.setdefault(h, item.id) != item.id:
                    raise ValueError(f"shared prompt between {hashes[h]} and {item.id}")
                shared[h].append(variant)
            seen = set()
            for variant, p in zip(VARIANTS, prompts, strict=True):
                h = p["prompt_sha256"]
                if h in seen and split == "train":
                    continue
                seen.add(h)
                rows[split].append(
                    {
                        "id": p["id"],
                        "source_id": item.id,
                        "lineage": item.name,
                        "topic": item.category,
                        "stage": item.stage,
                        "skills": list(item.skills),
                        "variant": variant,
                        "matching_variants": shared[h],
                        "source_sha256": sha(item.source),
                        "prompt_sha256": h,
                        "target_origin": "verified_reference_c",
                        "messages": [
                            {"role": "user", "content": p["prompt"]},
                            {"role": "assistant", "content": item.source},
                        ],
                    }
                )
            manifest.append(
                {
                    "id": item.id,
                    "lineage": item.name,
                    "split": split,
                    "stage": item.stage,
                    "topic": item.category,
                    "cases": ncases,
                    "source_sha256": sha(item.source),
                    "prompt_hashes": {v: p["prompt_sha256"] for v, p in zip(VARIANTS, prompts, strict=True)},
                }
            )
        for split, records in rows.items():
            (data / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
        dump(release / "source-manifest.json", manifest)
        dump(release / "overlap-review.json", review)
        dump(
            release / "build.json",
            {
                "source_counts": dict(counts),
                "row_counts": {s: len(r) for s, r in rows.items()},
                "case_seed": SEED,
                "compiler": subprocess.check_output(["gcc", "--version"], text=True).splitlines()[0],
                "generated_variants": len(specs) * len(VARIANTS),
                "split_salt": SALT,
                "target_origin": "verified_reference_c",
            },
        )
        (release / "README.md").write_text((HERE / "sft_dataset_card.md").read_text())
        release.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    export(args.destination, args.workers)
