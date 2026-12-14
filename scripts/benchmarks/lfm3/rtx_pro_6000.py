"""Compare packed LFM3 SFT with stock Halo on one 96 GB RTX PRO 6000.

Run inside the Blackwell image from the checkout, using a new directory outside it:

    python -m scripts.benchmarks.lfm3.rtx_pro_6000 --seq 8192 --batch 1 --out /tmp/lfm3-8k
"""

import argparse
import os
import sys
from pathlib import Path

from halo.configs.sft import LFM3_JOINED_PROJECTION_MIN_TOKENS, LFM3_LOSS_CHUNK_MULTIPLIER


def comparison_flags(sequence_length: int, batch_size: int) -> list[str]:
    """Select the precision and attention kernels for a fixed-size packed update."""
    if sequence_length < 1 or batch_size < 1:
        raise ValueError("Sequence length and batch size must be positive")
    tokens = sequence_length * batch_size
    if tokens <= 1024:
        return ["--precision", "bf16", "--gated-conv"]
    packed_mlp = (8192 <= tokens <= 32768 and tokens % 128 == 0) or (batch_size == 1 and sequence_length == 65536)
    precision = "compact-fp8"
    if packed_mlp:
        precision = "packed-int4" if sequence_length == 65536 else "nvfp4-backward"
    flags = [
        "--precision",
        precision,
        "--gated-conv",
        "--fused-loss",
        "--loss-chunk-multiplier",
        str(LFM3_LOSS_CHUNK_MULTIPLIER),
    ]
    if packed_mlp:
        flags.append("--fused-rms-norm")
    if precision == "compact-fp8" or (precision == "nvfp4-backward" and tokens >= LFM3_JOINED_PROJECTION_MIN_TOKENS):
        flags.append("--fused-gate-up")
    if tokens >= 8192 and precision != "nvfp4-backward":
        flags.extend(["--head-attention", "flex_attention"])
    if sequence_length == 65536 and batch_size == 1:
        flags.extend(["--checkpoint-attention", "--checkpoint-conv-layers", "8"])
    elif sequence_length >= 32768 and not packed_mlp:
        flags.extend(["--checkpoint-attention"])
    if sequence_length >= 65536:
        flags.extend(["--documents", "4096"])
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
