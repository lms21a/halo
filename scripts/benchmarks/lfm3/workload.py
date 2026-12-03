"""Validate the reference kit and recorded workload for a single-GPU LFM3 comparison."""

import math
from pathlib import Path

from scripts.benchmarks.reference.provenance import REQUIRED_KIT_FILES, kit_files, kit_fingerprint


def verify_reference_kit(head: Path, base: Path) -> None:
    """Require the baseline kit and identical contents for every kit file discovered in either tree."""
    if missing := [name for name in REQUIRED_KIT_FILES if not (base / name).is_file()]:
        raise ValueError(f"The baseline is missing required reference kit files: {', '.join(missing)}")
    fingerprints = kit_fingerprint(head, base, kit_files(head, base))
    if changed := [name for name, digests in fingerprints.items() if digests["head"] != digests["base"]]:
        raise ValueError(f"The reference kit differs between base and head: {', '.join(changed)}")


def recording_problems(record, steps, tokens_per_step, config_sha256):
    expected = {
        "world_size": 1,
        "data_parallel_size": 1,
        "num_steps": steps,
        "config_sha256": config_sha256,
        "tokens_per_step_list": [tokens_per_step] * steps,
        "parameter_steps": {"0": [1] * steps},
    }
    problems = [key for key, value in expected.items() if record.get(key) != value]
    for field in ("batch_digests", "layout_digests"):
        ranks = record.get(field, {})
        if set(ranks) != {"0"} or len(ranks["0"]) != steps or not all(ranks["0"]):
            problems.append(field)
    updated = record.get("stepped_parameters", {})
    if set(updated) != {"0"} or len(updated["0"]) != steps or not all(count > 0 for count in updated["0"]):
        problems.append("stepped_parameters")
    losses = record.get("losses", [])
    if len(losses) != steps or not all(loss is not None and math.isfinite(loss) for loss in losses):
        problems.append("losses")
    return problems
