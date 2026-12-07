"""Compare the previous and profiled NVFP4 recipes with stock Halo on one RTX PRO 6000."""

import argparse
import gzip
import importlib
import json
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PRESET = "186b40b3aacc332b7ccce91c86703d847e472039"


def read_member(archive, name):
    with tarfile.open(archive, "r:gz") as source:
        return source.extractfile(name).read()


def run(args, scratch, out):
    repo = scratch / "preset"
    subprocess.run(
        ["git", "clone", "--quiet", "--shared", "--no-checkout", str(HERE.parents[2]), str(repo)], check=True
    )
    subprocess.run(["git", "checkout", "--quiet", "--detach", PRESET], cwd=repo, check=True)
    source = HERE / "experiment.tar.gz"
    for name in ("formal.py", "profile_entry.py", "analyze.py"):
        (scratch / name).write_bytes(read_member(source, name))
    incumbent = read_member(HERE.parent / "lfm3-nvfp4" / "evidence.tar.gz", "nvfp4-refined.patch")
    payload = {
        "scratch": str(scratch),
        "points": [[args.seq, 1]],
        "incumbent": incumbent.decode(),
        "variants": {
            name: read_member(source, patch).decode()
            for name, patch in (("selected", "selected.patch"), ("deployment", "final.patch"))
        },
        "reprofile": args.profile,
    }
    os.environ.update(
        OMP_NUM_THREADS="4",
        TOKENIZERS_PARALLELISM="false",
        FLASH_ATTENTION_DETERMINISTIC="1",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        PYTHONDONTWRITEBYTECODE="1",
    )
    sys.path[:0] = [str(repo), str(scratch)]
    experiment = importlib.import_module("formal").experiment

    def artifact(name, data):
        with gzip.open(out / f"{name}.json.gz", "wt") as handle:
            json.dump(data, handle)

    experiment(repo, payload, artifact)
    with gzip.open(out / f"{args.seq}x1-report.json.gz", "rt") as handle:
        verdicts = json.load(handle)["verdict"]
    for control, verdict in verdicts.items():
        if not verdict["head_fits"] or (control == "incumbent" and not verdict["base_fits"]):
            raise RuntimeError(f"The expected {control} comparison did not fit")
        if verdict["fit_problems"] or not verdict["layouts_updates_environment_match"]:
            raise RuntimeError(f"Unstable fit or inconsistent workload against {control}")
        if failed := [key for key, result in verdict.get("checks", {}).items() if not result["pass"]]:
            raise RuntimeError(f"Failed checks against {control}: {failed}")
    if args.profile and not (out / f"{args.seq}x1-trace.json.gz").is_file():
        raise RuntimeError("The requested candidate profile did not finish")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, choices=(8192, 16384, 32768), required=True)
    parser.add_argument("--out", type=Path, required=True, help="New results directory outside the checkout")
    parser.add_argument("--profile", action="store_true", help="Record a separate Chrome trace of step six")
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(HERE.parents[2]):
        parser.error("--out must be new and outside the checkout")
    out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix="lfm3-profile-", dir=out.parent) as temporary:
        run(args, Path(temporary), out)


if __name__ == "__main__":
    main()
