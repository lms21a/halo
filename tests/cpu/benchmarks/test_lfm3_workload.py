"""The custom LFM3 point requires one fully packed batch and one logged loss per optimizer step."""

import json
import sys
from pathlib import Path

import pytest
import yaml
from datasets import Dataset, DatasetDict, load_from_disk

from scripts.before_training.prepare_dataset import parse_args
from scripts.benchmarks.lfm3 import compare
from scripts.benchmarks.lfm3.workload import (
    check_loss_drift,
    paired_projection_times,
    recording_problems,
    verify_reference_kit,
)
from scripts.benchmarks.reference.provenance import KIT_PATH, REQUIRED_KIT_FILES
from scripts.benchmarks.reference.rows import Point


def test_kit_verification_checks_both_trees_and_accepts_absent_optional_package_files(tmp_path):
    head, base = tmp_path / "head", tmp_path / "base"
    for root in (base, head):
        for name in REQUIRED_KIT_FILES:
            path = root / name
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("same")
    verify_reference_kit(head, base)

    for root in (head, base):
        extra = root / KIT_PATH / "extra.py"
        extra.touch()
        with pytest.raises(ValueError, match="extra.py"):
            verify_reference_kit(head, base)
        extra.unlink()

    required = REQUIRED_KIT_FILES[0]
    (head / required).write_text("changed")
    with pytest.raises(ValueError, match="differs"):
        verify_reference_kit(head, base)
    for root in (base, head):
        (root / required).unlink()
    with pytest.raises(ValueError, match="missing required"):
        verify_reference_kit(head, base)


def test_rejects_dropped_tokens_ranks_steps_digests_and_losses():
    full = {
        "world_size": 1,
        "data_parallel_size": 1,
        "num_steps": 2,
        "parameter_steps": {"0": [1, 1]},
        "stepped_parameters": {"0": [3, 3]},
        "config_sha256": "shared",
        "tokens_per_step_list": [16, 16],
        "batch_digests": {"0": ["a", "b"]},
        "layout_digests": {"0": ["c", "d"]},
        "losses": [0.5, 0.4],
    }
    assert recording_problems(full, 2, 16, "shared") == []
    for field, bad in {
        "world_size": 2,
        "data_parallel_size": 2,
        "num_steps": 1,
        "parameter_steps": {"0": [0, 1]},
        "stepped_parameters": {"0": [3, 0]},
        "config_sha256": "different",
        "tokens_per_step_list": [16, 15],
        "batch_digests": {"1": ["a", "b"]},
        "layout_digests": {"0": ["c"]},
        "losses": [0.5],
    }.items():
        assert recording_problems(full | {field: bad}, 2, 16, "shared") == [field]

    assert recording_problems(full | {"losses": [float("nan"), 0.5]}, 2, 16, "shared") == ["losses"]


def test_loss_drift_compares_every_step_in_its_own_repeat():
    base = [{"losses": [1.0, 0.0]}, {"losses": [2.0, 4.0]}]
    head = [{"losses": [1.0, 0.0]}, {"losses": [2.0, 3.99]}]
    verdict = check_loss_drift(base, head, 0.05)
    assert not verdict["pass"] and verdict["violations"] == 1
    assert (verdict["worst_repeat"], verdict["worst_step"]) == (2, 2)
    assert verdict["max_pct"] == pytest.approx(0.25)
    assert check_loss_drift(base, base, 0)["pass"]
    head[0]["losses"][1] = 0.00001
    assert check_loss_drift(base, head, 0.05)["max_pct"] is None


@pytest.mark.parametrize(("attention", "deterministic"), [(None, False), ("flash_attention_2", True)])
def test_shared_recipe_and_base_preparation_cli(monkeypatch, tmp_path, attention, deterministic):
    model = tmp_path / "model"
    model.mkdir()
    (model / "modeling_lfm3.py").write_text("# fixture")
    monkeypatch.setattr(compare, "snapshot_download", lambda *args, **kwargs: str(model))
    monkeypatch.setattr(compare, "fetch_sample", lambda *args, **kwargs: {"rows": 2})

    def prepare(command, tree, env, log, timeout):
        monkeypatch.setattr(sys, "argv", command[1:])
        args, config = parse_args()
        assert config.trust_remote_code and config.pack_sequences
        assert config.max_length == 16 and config.packing_strategy == "wrapped"
        assert config.mode == "text" and not config.train_on_completions_only
        Dataset.from_dict({"seq_lengths": [[4, 12], [15, 1]]}).save_to_disk(str(Path(args.output) / "train"))
        return compare.FITS

    monkeypatch.setattr(compare, "run_launch", prepare)
    path, _, data = compare._prepare(
        tmp_path, tmp_path, Point(16, 1), 2, 2, {}, attention, deterministic=deterministic
    )
    recipe = yaml.safe_load(path.read_text())
    assert recipe["model_name_or_path"] == str(model)
    assert recipe["use_liger_kernel"] and recipe["liger_kernel_config"] == {"cross_entropy": False, "rms_norm": False}
    assert recipe["attn_implementation"] == (attention or "sdpa")
    assert recipe.get("full_determinism", False) is deterministic
    assert compare._head_recipe(path, False) == path
    candidate = yaml.safe_load(compare._head_recipe(path, True).read_text())
    assert candidate["liger_kernel_config"].pop("fused_linear_cross_entropy") is True
    assert candidate == yaml.safe_load(path.read_text()) == recipe
    candidate = yaml.safe_load(compare._head_recipe(path, False, attention="flex_attention").read_text())
    assert candidate == dict(recipe, attn_implementation="flex_attention")
    assert yaml.safe_load(path.read_text()) == recipe
    for fused_loss in (False, True):
        candidate = yaml.safe_load(compare._head_recipe(path, fused_loss, adamw_8bit=True).read_text())
        if fused_loss:
            assert candidate["liger_kernel_config"].pop("fused_linear_cross_entropy") is True
        assert candidate == dict(recipe, optim="adamw_bnb_8bit")
        assert yaml.safe_load(path.read_text())["optim"] == "adamw_torch_fused"
    assert data["measured_document_lengths"] == [[4, 12], [15, 1]]


def test_long_context_uses_complete_rows_in_source_order_across_packing_groups(tmp_path):
    dataset = tmp_path / "packed"
    train = Dataset.from_dict({"seq_lengths": [[4, 12], [3], [2, 14], [16]], "row_id": [0, 1, 2, 3]})
    DatasetDict(train=train, test=train.select([1])).save_to_disk(str(dataset))
    (dataset / "metadata.json").write_text(json.dumps({"total_train_examples": 4, "total_test_examples": 1}))
    selected, indices, lengths = compare._full_training_rows(dataset, 3, 16)
    assert indices == [0, 2, 3] and lengths == [[4, 12], [2, 14], [16]]
    splits = load_from_disk(str(selected))
    assert list(splits["train"]["row_id"]) == [0, 2, 3]
    assert list(splits["test"]["row_id"]) == [1]
    assert json.loads((selected / "metadata.json").read_text()) == {
        "total_train_examples": 3,
        "total_test_examples": 1,
    }
    with pytest.raises(ValueError, match="fewer than 4 full"):
        compare._full_training_rows(dataset, 4, 16)


@pytest.mark.parametrize("offload", [["--offload-moments"], ["--offload-gib", "0"]])
def test_8bit_adamw_rejects_host_moments(monkeypatch, tmp_path, capsys, offload):
    monkeypatch.setattr(sys, "argv", ["compare", "--out", str(tmp_path / "out"), "--adamw-8bit", *offload])
    with pytest.raises(SystemExit) as error:
        compare.main()
    assert error.value.code == 2
    assert "--adamw-8bit cannot be combined" in capsys.readouterr().err


def test_warmup_oom_still_records_capacity_for_both_revisions(monkeypatch, tmp_path):
    out = tmp_path / "results"
    config = tmp_path / "sft.yaml"
    config.write_text("liger_kernel_config: {}")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "compare",
            "--out",
            str(out),
            "--precision",
            "compact-fp8",
            "--fused-gate-up",
            "--gated-conv",
            "--checkpoint-conv-layers",
            "2",
            "--checkpoint-attention",
            "--fused-loss",
            "--loss-chunk-multiplier",
            "8",
            "--offload-gib",
            "2",
        ],
    )
    monkeypatch.setattr(compare.torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(compare, "ensure_git_trusts_checkout", lambda repo: None)
    monkeypatch.setattr(compare, "resolve_commit", lambda *args: "base")
    monkeypatch.setattr(compare, "head_state", lambda repo: "head")
    monkeypatch.setattr(compare, "create_base_tree", lambda *args: tmp_path)
    monkeypatch.setattr(compare, "verify_reference_kit", lambda *args: None)
    monkeypatch.setattr(compare, "_prepare", lambda *args, **kwargs: (config, {}, {}))
    monkeypatch.setattr(compare, "run_launch", lambda *args: compare.DOES_NOT_FIT)

    assert compare.main() == 1
    report = json.loads((out / "comparison.json").read_text())
    assert not report["complete_and_comparable"]
    assert not report["point"]["base_fits"] and not report["point"]["head_fits"]
    for side in ("base", "head"):
        for launch in (r for r in report["launches"] if r["side"] == side):
            for flag in (
                "--lfm3_loss_chunk_multiplier=8",
                "--lfm3_fused_gate_up=true",
                "--lfm3_gated_conv=true",
                "--lfm3_checkpoint_conv_layers=2",
                "--lfm3_checkpoint_attention=true",
                "--optim=offloaded_adamw",
                "--optim_args=offload_gib=2",
            ):
                assert (flag in launch["command"]) == (side == "head")
        assert [r["stage"] for r in report["launches"] if r["side"] == side] == [
            "warmup",
            "repeat-1",
            "repeat-2",
            "repeat-3",
        ]


def test_projection_preview_matches_the_same_steps_and_rejects_different_work():
    record = {
        "world_size": 1,
        "data_parallel_size": 1,
        "num_steps": 3,
        "config_sha256": "same",
        "tokens_per_step_list": [8] * 3,
        "parameter_steps": {"0": [1] * 3},
        "stepped_parameters": {"0": [4] * 3},
        "batch_digests": {"0": ["a", "b", "c"]},
        "layout_digests": {"0": ["d", "e", "f"]},
        "losses": [2.0, 1.5, 1.0],
        "grad_norms": [1.0] * 3,
        "gpu_name": "sm120",
        "versions": {},
        "measured_from_step": 2,
        "step_times_s": [20.0, 1.0, 8.0],
    }
    other = record | {"step_times_s": [21.0, 2.0, 4.0]}
    schedules = [
        {
            "sources": {"control": "cs", "candidate": "ks"},
            "warm_calls": 1,
            "steps": [{"candidate": (i + j) % 2 == 1, "calls": 24} for i in range(3)],
        }
        for j in range(2)
    ]
    result = paired_projection_times((record, other), schedules)
    assert result["step_seconds"] == {"control": [2.0, 8.0], "candidate": [1.0, 4.0]}
    assert result["candidate_over_control_time"] == 0.5
    with pytest.raises(ValueError, match="sources"):
        paired_projection_times((record, other), [schedules[0], schedules[1] | {"sources": {}}])
    with pytest.raises(ValueError, match="same workload"):
        paired_projection_times((record, other), [schedules[0]] * 2)
    with pytest.raises(ValueError, match="losses"):
        paired_projection_times((record, other | {"losses": [2.0, 1.5, 1.1]}), schedules)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
