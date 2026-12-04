"""Export the frozen heldout-v1 test split to a local Hugging Face dataset directory."""

import argparse
import hashlib
import io
import json
import shutil
import tempfile
from pathlib import Path

from corpus import cases
from curriculum import topic, write_catalog
from optimized import VARIANTS
from pilot import build_prompt, suite_items

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
ARTIFACTS = HERE.parent / "artifacts" / "decompilation"
FREEZE = ARTIFACTS / "heldout-v1-freeze.json"
BASELINE = ARTIFACTS / "heldout-v1-glimmer.json"
# pilot.py imports all registered suites. Ship its runtime dependencies so the original grader works offline.
EVALUATOR_FILES = (
    "pilot.py",
    "driver.c",
    "corpus.py",
    "curriculum.py",
    "curriculum_algorithms.py",
    "curriculum_representation.py",
    "curriculum_streams.py",
    "hard_algorithms.py",
    "hard_numeric.py",
    "hard_records.py",
    "held_grids.py",
    "held_optimization.py",
    "held_records.py",
    "isolation.py",
    "optimized.py",
)


def digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def write_test_split(path, freeze, saved, scratch):
    items = suite_items("heldout")
    catalog = io.StringIO()
    write_catalog(catalog, items)
    if digest(catalog.getvalue()) != freeze["catalog_sha256"]:
        raise ValueError("held-out catalog differs from freeze")
    if list(VARIANTS) != freeze["variants"] or [i.id for i in items] != list(freeze["items"]):
        raise ValueError("held-out source or variant inventory differs from freeze")

    prompt_digest = hashlib.sha256()
    with path.open("x", encoding="utf-8", newline="\n") as out:
        for item in items:
            frozen = freeze["items"][item.id]
            fixtures = [(x, y, p.hex()) for x, y, p in cases(item, freeze["case_seed"])]
            case_hash = digest(json.dumps(fixtures, separators=(",", ":")))
            if digest(item.source) != frozen["source_sha256"] or case_hash != frozen["case_sha256"]:
                raise ValueError(f"source or cases differ from freeze for {item.id}")
            for variant in VARIANTS:
                key = f"{item.id}-{variant}"
                if saved is None:
                    row, _ = build_prompt(item, variant, scratch)
                else:
                    row = saved.pop(key, None)
                    if row is None:
                        raise ValueError(f"missing saved prompt {key}")
                prompt = row["prompt"]
                prompt_hash = frozen["prompt_sha256"][variant]
                if row["id"] != key or row["prompt_sha256"] != prompt_hash or digest(prompt) != prompt_hash:
                    raise ValueError(f"prompt differs from freeze for {key}")
                original = {"id": key, "prompt_sha256": prompt_hash, "prompt": prompt}
                prompt_digest.update((json.dumps(original) + "\n").encode("utf-8"))
                compiler, level = variant.split("-")
                example = {
                    "id": key,
                    "function_id": item.id,
                    "function_name": item.name,
                    "variant": variant,
                    "compiler": compiler,
                    "optimization": "-" + level,
                    "stage": item.stage,
                    "topic": topic(item),
                    "skills": list(item.skills),
                    "abi": item.kind,
                    "prompt": prompt,
                    "prompt_sha256": prompt_hash,
                    "reference_c": item.source,
                    "source_sha256": frozen["source_sha256"],
                    "case_sha256": case_hash,
                }
                out.write(json.dumps(example, ensure_ascii=False) + "\n")
    if saved:
        raise ValueError(f"unexpected saved prompt IDs: {sorted(saved)}")
    if prompt_digest.hexdigest() != freeze["prompts_sha256"]:
        raise ValueError("combined prompts differ from freeze")


def export(destination, prompts=None):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"choose a new destination: {destination}")
    freeze = json.loads(FREEZE.read_text())
    baseline = json.loads(BASELINE.read_text())
    if baseline["prompts_sha256"] != freeze["prompts_sha256"] or baseline["case_seed"] != freeze["case_seed"]:
        raise ValueError("baseline and freeze disagree on prompts or cases")
    saved = None
    if prompts is not None:
        saved = {}
        with prompts.open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["id"] in saved:
                    raise ValueError(f"duplicate saved prompt {row['id']}")
                saved[row["id"]] = row

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        scratch = Path(tmp)
        bundle = scratch / "dataset"
        data = bundle / "data"
        data.mkdir(parents=True)
        write_test_split(data / "test.jsonl", freeze, saved, scratch)
        shutil.copyfile(HERE / "heldout_dataset_card.md", bundle / "README.md")
        metadata = bundle / "metadata"
        metadata.mkdir()
        for artifact in (FREEZE, BASELINE):
            shutil.copyfile(artifact, metadata / artifact.name)
        evaluator = bundle / "evaluator"
        evaluator.mkdir()
        for name in EVALUATOR_FILES:
            shutil.copyfile(HERE / name, evaluator / name)
        for name in ("LICENSE", "APACHE-2.0.txt"):
            shutil.copyfile(REPO / name, evaluator / name)
        if (REPO / "NOTICE").is_file():
            shutil.copyfile(REPO / "NOTICE", evaluator / "NOTICE")
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path, help="new local dataset directory")
    parser.add_argument(
        "--prompts", type=Path, help="reuse previously exported held-out prompts after hash verification"
    )
    args = parser.parse_args()
    export(args.output_dir, args.prompts)
