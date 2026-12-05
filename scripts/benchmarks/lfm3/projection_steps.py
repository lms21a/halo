"""Replay two gate/up implementations within a real SFT launch for development timing."""

import argparse
import hashlib
import json
import os
import runpy
import sys
from pathlib import Path
from unittest.mock import patch

import torch
from transformers import TrainerCallback

import halo.entrypoints.script as entrypoint
from halo.kernels.lfm3.ada import swiglu
from scripts.benchmarks.lfm3.projection_screen import load_projection
from scripts.benchmarks.lfm3.workload import paired_projection_times


class ProjectionSchedule(TrainerCallback):
    def __init__(self, candidate, offset):
        self.kernels = (swiglu._paired_projections, candidate)
        self.offset = offset
        self.active = None
        self.warm_calls = 0
        self.calls = 0
        self.steps = []

    def __getitem__(self, grid):
        if self.active is not None:
            self.calls += 1
            return self.kernels[self.active][grid]

        def warm(*args, **kwargs):
            # Both kernels overwrite the same two outputs. Leave the control's result for model initialization.
            self.kernels[1][grid](*args, **kwargs)
            self.kernels[0][grid](*args, **kwargs)
            self.warm_calls += 1

        return warm

    def on_step_begin(self, args, state, control, **kwargs):
        if not self.warm_calls:
            raise RuntimeError("The model did not warm the two projection kernels")
        self.active = (state.global_step + self.offset) % 2
        self.calls = 0

    def on_step_end(self, args, state, control, **kwargs):
        if self.calls == 0:
            raise RuntimeError("The training step did not use the scheduled projection")
        self.steps.append({"candidate": bool(self.active), "calls": self.calls})


def main():
    if sys.argv[1:2] == ["compare"]:
        parser = argparse.ArgumentParser(description="Compare two complementary projection previews")
        parser.add_argument("records", type=Path, nargs=2)
        parser.add_argument("assignments", type=Path, nargs=2)
        args = parser.parse_args(sys.argv[2:])
        report = paired_projection_times(
            [json.loads(path.read_text()) for path in args.records],
            [json.loads(path.read_text()) for path in args.assignments],
        )
        print(json.dumps(report, indent=2))  # noqa: T201
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument(
        "--offset", type=int, choices=(0, 1), required=True, help="Reverse assignments in the second launch"
    )
    parser.add_argument("--out", required=True, type=Path, help="New JSON file for step assignments")
    parser.add_argument("config", type=Path)
    args, trainer_flags = parser.parse_known_args()
    if args.out.exists() or not os.environ.get("REF_OUT"):
        parser.error("Provide a new --out path and set REF_OUT to the recorder output path")
    if args.out.resolve() == Path(os.environ["REF_OUT"]).resolve():
        parser.error("The assignments and the trainer record need separate output paths")
    if int(os.environ.get("WORLD_SIZE", "1")) != 1 or torch.cuda.get_device_capability() != (12, 0):
        parser.error("Use one SM120 GPU")
    sources = {
        "control": hashlib.sha256(Path(swiglu.__file__).read_bytes()).hexdigest(),
        "candidate": hashlib.sha256(args.candidate.read_bytes()).hexdigest(),
    }
    schedule = ProjectionSchedule(load_projection(args.candidate, 0), args.offset)
    original = entrypoint.configure_balancing_and_build_callbacks

    def callbacks(*args, **kwargs):
        return [*original(*args, **kwargs), schedule]

    recorder = "scripts/benchmarks/reference/recording.py"
    sys.argv = [recorder, "scripts/training/sft.py", str(args.config), *trainer_flags]
    with (
        patch.object(swiglu, "_paired_projections", schedule),
        patch.object(entrypoint, "configure_balancing_and_build_callbacks", callbacks),
    ):
        runpy.run_path(recorder, run_name="__main__")
    args.out.write_text(
        json.dumps({"sources": sources, "warm_calls": schedule.warm_calls, "steps": schedule.steps}, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
