"""Package the verified GLM traces and GCC validation references for Hugging Face Datasets."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
ARTIFACTS = HERE.parent / "artifacts" / "decompilation"


def verified_rows(path, expected_digest):
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != expected_digest:
        raise ValueError(f"{path.name} differs from the recorded release")
    return [json.loads(line) for line in payload.splitlines()]


def teacher_usage(final_report):
    usage = {}
    for report, cap in [("glm54-sft-train", 16384), ("glm54-sft-train-64k", 65536)]:
        with (ARTIFACTS / f"{report}-per-prompt.csv").open(newline="") as stream:
            for row in csv.DictReader(stream):
                if row["accepted_for_sft"] == "True":
                    usage[row["id"]] = (cap, int(row["output_tokens"]), int(row["reasoning_tokens"]))
    for attempt in final_report["attempts"]:
        if attempt["grade"] == "passed":
            tokens = attempt["usage"]
            usage[attempt["id"]] = (
                final_report["max_tokens"],
                tokens["completion_tokens"],
                tokens["reasoning_tokens"],
            )
    return usage


def export(reference_dir, accepted_path, destination):
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"choose a new destination: {destination}")
    freeze = json.loads((ARTIFACTS / "gcc-sft-v1.json").read_text())
    final = json.loads((ARTIFACTS / "glm54-sft-train-final.json").read_text())
    rows = {
        split: verified_rows(reference_dir / path, freeze["files_sha256"][path])
        for split, path in [("train", "data/train.jsonl"), ("validation", "data/validation.jsonl")]
    }
    accepted = verified_rows(accepted_path, final["combined_sft_sha256"])
    traces = {row["id"]: row for row in accepted}
    usage = teacher_usage(final)
    if (
        len(traces) != len(accepted)
        or set(traces) != {r["id"] for r in rows["train"]}
        or traces.keys() != usage.keys()
    ):
        raise ValueError("accepted trace IDs and usage must match the entire frozen training split")
    for split, records in rows.items():
        for row in records:
            user, assistant = row["messages"]
            cap = output_tokens = reasoning_tokens = None
            if split == "train":
                trace = traces[row["id"]]
                teacher_user, assistant = trace["messages"]
                if (
                    teacher_user != user
                    or trace["source_id"] != row["source_id"]
                    or trace["prompt_sha256"] != row["prompt_sha256"]
                    or not assistant["reasoning_content"]
                ):
                    raise ValueError(f"trace identity or reasoning mismatch for {row['id']}")
                cap, output_tokens, reasoning_tokens = usage[row["id"]]
                row["target_origin"] = "nebius_teacher_completion"
            row["messages"] = [
                {"role": user["role"], "content": user["content"], "reasoning_content": None},
                {
                    "role": assistant["role"],
                    "content": assistant["content"],
                    "reasoning_content": assistant.get("reasoning_content"),
                },
            ]
            row.update(max_tokens=cap, output_tokens=output_tokens, reasoning_tokens=reasoning_tokens)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        bundle = Path(tmp) / "dataset"
        data = bundle / "data"
        data.mkdir(parents=True)
        # Use the training types for nullable teacher fields in the reference validation split.
        train = pa.Table.from_pylist(rows["train"])
        validation = pa.Table.from_pylist(rows["validation"], schema=train.schema)
        pq.write_table(train, data / "train.parquet", compression="zstd")
        pq.write_table(validation, data / "validation.parquet", compression="zstd")
        shutil.copyfile(HERE / "teacher_dataset_card.md", bundle / "README.md")
        files = [bundle / "README.md", data / "train.parquet", data / "validation.parquet"]
        (bundle / "SHA256SUMS").write_text(
            "".join(
                f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {path.relative_to(bundle).as_posix()}\n"
                for path in files
            )
        )
        bundle.rename(destination)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference_dir", type=Path, help="directory produced by build_sft.py")
    parser.add_argument("accepted_jsonl", type=Path, help="final merged 467-row teacher export")
    parser.add_argument("destination", type=Path, help="new dataset repository folder")
    args = parser.parse_args()
    export(args.reference_dir, args.accepted_jsonl, args.destination)
