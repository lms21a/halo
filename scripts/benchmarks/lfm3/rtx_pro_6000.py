"""Compare packed LFM3 SFT with stock Halo on one 96 GB RTX PRO 6000.

Run inside the Blackwell image from the checkout, using a new directory outside it:

    python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 8192 --batch 1 --out /tmp/lfm3-8k
"""

import argparse
import os
import sys
from pathlib import Path


def comparison_flags(sequence_length: int, batch_size: int) -> list[str]:
    """Choose BF16 for small updates and recompute activations at the measured long-context limit."""
    if sequence_length < 1 or batch_size < 1:
        raise ValueError("Sequence length and batch size must be positive")
    if sequence_length * batch_size <= 1024:
        return ["--precision", "bf16", "--gated-conv"]
    packed_mlp = batch_size == 1 and sequence_length in (8192, 16384)
    flags = [
        "--precision",
        "packed-int4" if packed_mlp else "compact-fp8",
        "--gated-conv",
        "--fused-loss",
        "--fused-rms-norm" if packed_mlp else "--fused-gate-up",
        "--loss-chunk-multiplier",
        "16",
    ]
    if sequence_length >= 32768:
        flags.extend(["--checkpoint-attention"])
    return flags


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seq", type=int, required=True, help="Tokens per packed row")
    parser.add_argument("--batch", type=int, required=True, help="Packed rows per optimizer update")
    parser.add_argument("--out", type=Path, required=True, help="New output directory outside the checkout")
    args = parser.parse_args()
    try:
        flags = comparison_flags(args.seq, args.batch)
    except ValueError as exc:
        parser.error(str(exc))
    os.execv(
        sys.executable,
        [
            sys.executable,
            "-m",
            "scripts.benchmarks.lfm3.compare",
            "--seq",
            str(args.seq),
            "--batch",
            str(args.batch),
            "--out",
            str(args.out),
            *flags,
        ],
    )


if __name__ == "__main__":
    main()
