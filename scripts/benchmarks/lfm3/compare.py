"""Compare one packed LFM3 SFT shape on one GPU with python -m scripts.benchmarks.lfm3.compare."""

import argparse
import json
import math
import os
import statistics
import sys
import time
from itertools import islice
from pathlib import Path

import torch
import yaml
from datasets import DatasetDict, load_from_disk
from huggingface_hub import snapshot_download
from huggingface_hub.constants import HF_HUB_CACHE

from halo.kernels.lfm3.mlp_precision import MODES
from scripts.benchmarks.lfm3.workload import check_loss_drift, recording_problems, verify_reference_kit
from scripts.benchmarks.reference.compare import launch_plan
from scripts.benchmarks.reference.judging import MIN_REPEATS, compare_digests, judge_point
from scripts.benchmarks.reference.launching import DOES_NOT_FIT, FITS, run_launch
from scripts.benchmarks.reference.preparation import fetch_sample
from scripts.benchmarks.reference.provenance import (
    create_base_tree,
    ensure_git_trusts_checkout,
    file_sha256,
    head_state,
)
from scripts.benchmarks.reference.rows import CHECKS, MEASURED_FROM_STEP, Point
from tests.common.equivalence.revisions import resolve_commit

REPO = Path(__file__).resolve().parents[3]
RECIPE = REPO / "examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml"
RECORDER = "scripts/benchmarks/reference/recording.py"
TRAIN = "scripts/training/sft.py"


def _write(path, data):
    path.write_text(json.dumps(data, indent=2) + "\n")


def _full_training_rows(dataset, count, length):
    """Use the first complete rows in source order on both revisions, preserving every document boundary."""
    train = load_from_disk(str(dataset / "train"))
    indices = list(islice((i for i, parts in enumerate(train["seq_lengths"]) if sum(parts) == length), count))
    if len(indices) != count:
        raise ValueError(f"The bake holds fewer than {count} full {length}-token rows. Increase --documents.")
    selected = train.select(indices)
    lengths = list(selected["seq_lengths"])
    if not any(len(parts) > 1 for parts in lengths):
        raise ValueError("The measured rows must include multi-document rows. Increase --documents.")
    if indices[-1] >= count:
        # TRL wraps each packing group separately. At long contexts a group's short tail can precede step ten.
        complete = dataset.with_name(dataset.name + "-full")
        DatasetDict(train=selected, test=load_from_disk(str(dataset / "test"))).save_to_disk(str(complete))
        metadata = json.loads((dataset / "metadata.json").read_text())
        _write(complete / "metadata.json", metadata | {"total_train_examples": count})
        dataset = complete
    return dataset, indices, lengths


def _prepare(base, out, point, steps, documents, environment, attention=None, *, deterministic=False):
    source = yaml.safe_load(RECIPE.read_text())
    repo_id, revision = source["model_name_or_path"], source["model_revision"]
    hub_cache = Path(HF_HUB_CACHE).expanduser().resolve()
    if hub_cache.is_relative_to(REPO) or hub_cache.is_relative_to(base):
        hub_cache = out / "hub"
    model = snapshot_download(
        repo_id,
        revision=revision,
        cache_dir=hub_cache,
        allow_patterns=["*.safetensors", "*.json", "*.py", "*.model", "*.txt", "*.jinja"],
        ignore_patterns=["*/*"],
    )
    source_hash = file_sha256(Path(model) / "modeling_lfm3.py")
    if not source_hash:
        raise ValueError(f"The pinned snapshot at {model} lacks modeling_lfm3.py")
    sample = out / "fineweb.parquet"
    source_data = fetch_sample(sample, rows=documents)
    dataset = out / "packed"
    command = [
        sys.executable,
        "scripts/before_training/prepare_dataset.py",
        f"--input={sample}",
        f"--output={dataset}",
        f"--model_name_or_path={model}",
        "--trust_remote_code",
        "--mode=text",
        "--text_field=text",
        "--pack_sequences=true",
        "--packing_strategy=wrapped",
        f"--max_length={point.seq}",
        "--num_proc=1",
        "--test_size=0.02",
    ]
    status = run_launch(command, base, {**environment, "CUDA_VISIBLE_DEVICES": ""}, out / "prepare.log", 900)
    if status != FITS:
        raise RuntimeError(f"Data preparation {status}. See {out / 'prepare.log'}")
    dataset, indices, lengths = _full_training_rows(dataset, steps * point.batch, point.seq)
    recipe = {
        "model_name_or_path": model,
        "model_revision": revision,
        "trust_remote_code": True,
        "attn_implementation": attention or source["attn_implementation"],
        "use_liger_kernel": source["use_liger_kernel"],
        "liger_kernel_config": source["liger_kernel_config"],
        "bf16": True,
        "dataset": str(dataset),
        "max_length": point.seq,
        "packing": True,
        "packing_strategy": "wrapped",
        "train_on_completions_only": False,
        "remove_unused_columns": False,
        "per_device_train_batch_size": point.batch,
        "gradient_accumulation_steps": 1,
        "max_steps": steps,
        "learning_rate": source["learning_rate"],
        "lr_scheduler_type": "constant",
        "optim": "adamw_torch_fused",
        "bf16_optimizer": False,
        "gradient_checkpointing": False,
        "train_sampling_strategy": "sequential",
        "seed": 42,
        "data_seed": 42,
        "save_strategy": "no",
        "eval_strategy": "no",
        "logging_steps": 1,
        "logging_first_step": True,
        "report_to": "none",
        "dataloader_num_workers": 0,
        "enable_efficiency_metrics": True,
        "output_dir": str(out / "training"),
    }
    if deterministic:
        recipe["full_determinism"] = True
    config = out / "sft.yaml"
    config.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return (
        config,
        {"id": repo_id, "revision": revision, "modeling_sha256": source_hash},
        {
            **source_data,
            "subset": "sample-10BT",
            "packing": "wrapped",
            "preparation_command": command,
            "measured_packed_row_indices": indices,
            "measured_document_lengths": lengths,
        },
    )


def _head_recipe(config, fused_loss, *, adamw_8bit=False, attention=None):
    if not (fused_loss or adamw_8bit or attention):
        return config
    recipe = yaml.safe_load(config.read_text())
    if attention is not None:
        recipe["attn_implementation"] = attention
    if fused_loss:
        recipe["liger_kernel_config"]["fused_linear_cross_entropy"] = True
    if adamw_8bit:
        recipe["optim"] = "adamw_bnb_8bit"
    candidate = config.with_name("sft-head.yaml")
    candidate.write_text(yaml.safe_dump(recipe, sort_keys=False))
    return candidate


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out", type=Path, required=True, help="New directory on mounted scratch, outside the checkout."
    )
    parser.add_argument(
        "--attention", choices=("sdpa", "flash_attention_2"), help="Attention backend on both revisions."
    )
    parser.add_argument(
        "--head-attention",
        choices=("sdpa", "flex_attention"),
        help="Override the candidate attention backend while keeping the baseline recipe.",
    )
    parser.add_argument(
        "--report-loss-drift-pct",
        "--max-loss-drift-pct",
        type=float,
        help="Run deterministically and report paired drift above this percentage as a diagnostic.",
    )
    parser.add_argument(
        "--precision",
        choices=("bf16", *MODES),
        default="compact-fp8",
        help="Candidate learner precision. Use bf16 for the existing BF16 MLP arithmetic.",
    )
    parser.add_argument("--retain-mlp-layers", type=int, help="Number of candidate compact MLPs retaining gates.")
    parser.add_argument(
        "--gated-conv", action="store_true", help="Fuse the candidate width-seven convolution and its gates."
    )
    parser.add_argument(
        "--checkpoint-attention", action="store_true", help="Recompute candidate attention during backward."
    )
    parser.add_argument(
        "--offload-moments", action="store_true", help="Store the candidate AdamW moments in host memory."
    )
    parser.add_argument(
        "--adamw-8bit", action="store_true", help="Use non-paged bitsandbytes AdamW on the GPU for the candidate."
    )
    parser.add_argument(
        "--offload-gib", type=int, help="Maximum GiB of candidate AdamW moment pairs to place on the host."
    )
    parser.add_argument(
        "--checkpoint-conv-layers", type=int, default=0, help="Number of candidate gated convolutions to recompute."
    )
    parser.add_argument(
        "--fused-gate-up",
        action="store_true",
        help="Fuse the candidate compact or NVFP4-backward MLP gate and up projections.",
    )
    parser.add_argument("--loss-chunk-multiplier", type=int, help="Liger chunk budget multiplier with --fused-loss.")
    parser.add_argument("--fused-rms-norm", action="store_true", help="Fuse packed RMSNorm on the SM120 candidate.")
    parser.add_argument("--fused-loss", action="store_true", help="Fuse the candidate LM head and cross-entropy.")
    parser.add_argument("--seq", type=int, default=1024)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=MIN_REPEATS)
    parser.add_argument(
        "--documents", type=int, default=1024, help="Take this many documents from the pinned FineWeb-Edu shard."
    )
    args = parser.parse_args()
    if args.checkpoint_conv_layers < 0 or (args.checkpoint_conv_layers and not args.gated_conv):
        parser.error("--checkpoint-conv-layers requires a nonnegative count and --gated-conv for recomputation")
    if args.fused_gate_up and args.precision not in ("compact-fp8", "compact-block", "nvfp4-backward"):
        parser.error("--fused-gate-up requires compact-fp8, compact-block or nvfp4-backward")
    if args.loss_chunk_multiplier is not None and (not args.fused_loss or args.loss_chunk_multiplier < 1):
        parser.error("--loss-chunk-multiplier requires --fused-loss and a positive integer")
    if args.offload_gib is not None:
        if args.offload_gib < 0:
            parser.error("--offload-gib must be nonnegative")
        args.offload_moments = True
    if args.adamw_8bit and args.offload_moments:
        parser.error("--adamw-8bit cannot be combined with --offload-moments or --offload-gib")
    if args.retain_mlp_layers is not None and (
        args.retain_mlp_layers < 0 or args.precision not in ("compact-fp8", "compact-block")
    ):
        parser.error("--retain-mlp-layers requires a nonnegative count and a compact precision mode")
    limit = args.report_loss_drift_pct
    if limit is not None and (not math.isfinite(limit) or limit < 0):
        parser.error("--report-loss-drift-pct must be a finite nonnegative percentage")
    if args.repeats < MIN_REPEATS or args.steps < MEASURED_FROM_STEP or min(args.batch, args.seq, args.documents) < 1:
        parser.error(
            f"Use at least {MIN_REPEATS} repeats and {MEASURED_FROM_STEP} steps, "
            "with positive batch, sequence and document counts."
        )
    out = args.out.resolve()
    if out.is_relative_to(REPO) or out.exists():
        parser.error("--out must be a new directory outside the checkout")
    if not torch.cuda.is_available():
        parser.error("This comparison uses one CUDA GPU in the Halo image.")
    started = time.monotonic()
    ensure_git_trusts_checkout(REPO)
    baseline = resolve_commit(REPO, yaml.safe_load((REPO / "competition/submission.yaml").read_text())["base_commit"])
    head = head_state(REPO)
    out.mkdir(parents=True)
    base = create_base_tree(REPO, baseline, out / "base")
    verify_reference_kit(REPO, base)
    visible = (os.environ.get("CUDA_VISIBLE_DEVICES") or "0").split(",")[0].strip()
    env = {
        "CUDA_VISIBLE_DEVICES": visible,
        "HF_HUB_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_DATASETS_CACHE": str(out / "datasets-cache"),
        "HF_MODULES_CACHE": str(out / "modules"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "REF_CANON": "",
        "REF_SIGNALS": "",
    }
    point = Point(args.seq, args.batch)
    if limit is not None:
        env["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    config, model, data = _prepare(
        base, out, point, args.steps, args.documents, env, args.attention, deterministic=limit is not None
    )
    configs = {
        "base": config,
        "head": _head_recipe(config, args.fused_loss, adamw_8bit=args.adamw_8bit, attention=args.head_attention),
    }
    hashes = {side: file_sha256(path) for side, path in configs.items()}
    report = {
        "scope": "Custom one-GPU LFM3 SFT point. The track's full shape sweep is outstanding.",
        "base_commit": baseline,
        "head": head,
        "model": model,
        "dataset": data,
        "config_sha256": hashes["base"],
        "head_config_sha256": hashes["head"],
        "head_attention": args.head_attention,
        "head_adamw_8bit": args.adamw_8bit,
        "head_offload_gib": args.offload_gib,
        "head_offload_moments": args.offload_moments,
        "head_checkpoint_conv_layers": args.checkpoint_conv_layers,
        "head_fused_rms_norm": args.fused_rms_norm,
        "head_fused_gate_up": args.fused_gate_up,
        "head_gated_conv": args.gated_conv,
        "head_checkpoint_attention": args.checkpoint_attention,
        "head_fused_loss": args.fused_loss,
        "head_loss_chunk_multiplier": args.loss_chunk_multiplier,
        "head_precision": args.precision,
        "head_retain_mlp_layers": args.retain_mlp_layers,
        "sequence_length": args.seq,
        "batch_size": args.batch,
        "steps": args.steps,
        "repeats": args.repeats,
        "launches": [],
    }
    result_path = out / "comparison.json"
    _write(result_path, report)
    trees = {"base": base, "head": REPO}
    runs = {"base": [], "head": []}
    plan = [("base", "warmup"), ("head", "warmup")] + [
        (side, f"repeat-{repeat + 1}") for _, side, repeat in launch_plan([point], args.repeats)
    ]
    for side, name in plan:
        if head_state(REPO) != head or file_sha256(configs[side]) != hashes[side]:
            raise ValueError("The checkout or training recipe changed during the comparison.")
        directory = out / f"{name}-{side}"
        directory.mkdir()
        recording = directory / "recording.json"
        command = [sys.executable, RECORDER, TRAIN, str(configs[side]), f"--output_dir={directory / 'training'}"]
        if side == "head" and args.precision != "bf16":
            command.append(f"--lfm3_precision={args.precision}")
            if args.retain_mlp_layers is not None:
                command.append(f"--lfm3_retain_mlp_layers={args.retain_mlp_layers}")
        if side == "head" and args.offload_moments:
            command.append("--optim=offloaded_adamw")
            if args.offload_gib is not None:
                command.append(f"--optim_args=offload_gib={args.offload_gib}")
        if side == "head" and args.loss_chunk_multiplier is not None:
            command.append(f"--lfm3_loss_chunk_multiplier={args.loss_chunk_multiplier}")
        if side == "head" and args.fused_rms_norm:
            command.append("--lfm3_fused_rms_norm=true")
        if side == "head" and args.fused_gate_up:
            command.append("--lfm3_fused_gate_up=true")
        if side == "head" and args.gated_conv:
            command.append("--lfm3_gated_conv=true")
            if args.checkpoint_conv_layers:
                command.append(f"--lfm3_checkpoint_conv_layers={args.checkpoint_conv_layers}")
        if side == "head" and args.checkpoint_attention:
            command.append("--lfm3_checkpoint_attention=true")
        print(f"[lfm3] {name} {side}: {directory}", flush=True)
        status = run_launch(command, trees[side], {**env, "REF_OUT": str(recording)}, directory / "launch.log", 900)
        report["launches"].append(
            {"side": side, "stage": name, "status": status, "directory": str(directory), "command": command}
        )
        report["elapsed_seconds"] = time.monotonic() - started
        _write(result_path, report)
        if status not in (FITS, DOES_NOT_FIT):
            raise RuntimeError(f"{name} {side} {status}. See {directory / 'launch.log'}")
        if status == FITS:
            record = json.loads(recording.read_text()) | {"launch_dir": str(directory)}
            if problems := recording_problems(record, args.steps, args.seq * args.batch, hashes[side]):
                raise ValueError(f"Unexpected {', '.join(problems)} in {recording}")
        else:
            record = None
        if name != "warmup":
            runs[side].append(record)
    result = judge_point(point, runs["base"], runs["head"], CHECKS)
    if limit is not None and result["base_fits"] and result["head_fits"]:
        result["paired_loss_drift_diagnostic"] = check_loss_drift(runs["base"], runs["head"], limit)
    for side, launches in runs.items():
        if result[f"{side}_fits"]:
            step_times = [run["steady_wall_s"] / (args.steps - MEASURED_FROM_STEP + 1) for run in launches]
            result[f"{side}_seconds_per_step"] = statistics.median(step_times)
    records = [run for side_runs in runs.values() for run in side_runs if run is not None]
    if records:
        expected = records[0]
        result["layouts_updates_environment_match"] = all(
            not compare_digests(expected["layout_digests"], run["layout_digests"])
            and (run["versions"], run["gpu_name"]) == (expected["versions"], expected["gpu_name"])
            and run["stepped_parameters"] == expected["stepped_parameters"]
            for run in records
        )
    report["point"] = result
    report["elapsed_seconds"] = time.monotonic() - started
    report["completed_within_30_minutes"] = report["elapsed_seconds"] <= 1800
    report["complete_and_comparable"] = (
        result["base_fits"]
        and result["head_fits"]
        and result["layouts_updates_environment_match"]
        and all(check["pass"] for check in result["checks"].values())
        and all(file_sha256(path) == hashes[side] for side, path in configs.items())
        and head_state(REPO) == head
    )
    _write(result_path, report)
    print(f"[lfm3] wrote {result_path}", flush=True)
    return 0 if report["complete_and_comparable"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
