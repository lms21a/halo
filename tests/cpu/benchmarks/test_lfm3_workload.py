"""The custom LFM3 point requires one fully packed batch and one logged loss per optimizer step."""

import pytest

from scripts.benchmarks.lfm3.workload import recording_problems, verify_reference_kit
from scripts.benchmarks.reference.provenance import KIT_PATH, REQUIRED_KIT_FILES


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
        "config_sha256": "different",
        "tokens_per_step_list": [16, 15],
        "batch_digests": {"1": ["a", "b"]},
        "layout_digests": {"0": ["c"]},
        "losses": [0.5],
    }.items():
        assert recording_problems(full | {field: bad}, 2, 16, "shared") == [field]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
