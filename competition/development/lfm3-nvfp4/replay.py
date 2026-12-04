"""Replay the measured 8K NVFP4 backward experiment against stock Halo on one RTX PRO 6000."""

import argparse
import os
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

# This revision contains the FlexAttention comparison and descends from the competition base.
REVISION = "deb7c224035affbf0077b7390f745fb3dd4c561e"
EVIDENCE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="New results directory on scratch outside the checkout")
    args = parser.parse_args()
    repo = EVIDENCE.parents[2]
    out = args.out.resolve()
    if out.exists() or out.is_relative_to(repo):
        parser.error("--out must be a new directory outside the checkout")
    out.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(EVIDENCE / "evidence.tar.gz", "r:gz") as archive:
        patch = archive.extractfile("nvfp4-refined.patch").read()
    with tempfile.TemporaryDirectory(prefix="lfm3-nvfp4-", dir=out.parent) as temporary:
        checkout = Path(temporary) / "halo"
        subprocess.run(["git", "clone", "--quiet", "--shared", "--no-checkout", str(repo), str(checkout)], check=True)
        subprocess.run(["git", "checkout", "--quiet", "--detach", REVISION], cwd=checkout, check=True)
        subprocess.run(["git", "apply", "--recount", "-"], input=patch, cwd=checkout, check=True)
        env = {
            **os.environ,
            "PYTHONPATH": str(checkout),
            "LFM_TRIAL": "allgrad",
            "PYTORCH_ALLOC_CONF": "expandable_segments:True",
            "FLASH_ATTENTION_DETERMINISTIC": "1",
        }
        subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.benchmarks.lfm3.rtx_pro_6000",
                "--seq",
                "8192",
                "--batch",
                "1",
                "--out",
                str(out),
            ],
            cwd=checkout,
            env=env,
            check=True,
        )


if __name__ == "__main__":
    main()
