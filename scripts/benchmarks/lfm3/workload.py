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


def check_loss_drift(base_runs, head_runs, limit_pct):
    """Compare each recorded optimizer step to the same step and repeat on the base."""
    worst = None
    violations = 0
    for repeat, (base, head) in enumerate(zip(base_runs, head_runs, strict=True), start=1):
        for step, (ref, value) in enumerate(zip(base["losses"], head["losses"], strict=True), start=1):
            delta = abs(value - ref)
            drift = 100 * delta / abs(ref) if ref else (0.0 if delta == 0 else math.inf)
            if drift > limit_pct:
                violations += 1
            if worst is None or drift > worst[0]:
                worst = (drift, repeat, step, ref, value)
    if worst is None:
        raise ValueError("A loss drift check needs at least one paired loss")
    drift, repeat, step, ref, value = worst
    return {
        "limit_pct": limit_pct,
        "max_pct": drift if math.isfinite(drift) else None,
        "worst_repeat": repeat,
        "worst_step": step,
        "base_loss": ref,
        "head_loss": value,
        "violations": violations,
        "pass": violations == 0,
    }


def paired_projection_times(records, assignments):
    """Collect synchronized same-step timings from two complementary full-training previews."""
    sources = assignments[0].get("sources", {})
    if set(sources) != {"control", "candidate"} or sources != assignments[1].get("sources"):
        raise ValueError("The two runs must use the same projection sources")
    left, right = records
    for field in (
        "config_sha256",
        "num_steps",
        "measured_from_step",
        "gpu_name",
        "versions",
        "world_size",
        "data_parallel_size",
        "batch_digests",
        "layout_digests",
        "tokens_per_step_list",
        "parameter_steps",
        "stepped_parameters",
        "losses",
        "grad_norms",
    ):
        if left[field] != right[field]:
            raise ValueError(f"The two runs differ on {field}")
    steps = left["num_steps"]
    first = left["measured_from_step"]
    if not 1 <= first <= steps:
        raise ValueError("The recordings have no steady window")
    for record, schedule in zip(records, assignments, strict=True):
        problems = recording_problems(record, steps, left["tokens_per_step_list"][0], left["config_sha256"])
        if (
            problems
            or not schedule["warm_calls"]
            or len(schedule["steps"]) != steps
            or len(record["step_times_s"]) != steps
        ):
            raise ValueError(f"Incomplete recording or schedule: {problems}")
    timings = {"control": [], "candidate": []}
    for i, (a, b) in enumerate(zip(assignments[0]["steps"], assignments[1]["steps"], strict=True)):
        if a["candidate"] == b["candidate"] or a["calls"] != b["calls"] or a["calls"] < 1:
            raise ValueError(f"Both kernels must run on the same workload at step {i + 1}")
        if i + 1 >= first:
            for record, choice in zip(records, (a, b), strict=True):
                seconds = record["step_times_s"][i]
                if not math.isfinite(seconds) or seconds <= 0:
                    raise ValueError(f"Invalid duration at step {i + 1}")
                timings["candidate" if choice["candidate"] else "control"].append(seconds)
    return {
        "scope": "development preview",
        "step_seconds": timings,
        "candidate_over_control_time": sum(timings["candidate"]) / sum(timings["control"]),
    }
