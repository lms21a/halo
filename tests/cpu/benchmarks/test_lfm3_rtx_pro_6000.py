"""Check the measured token and sequence boundaries for one RTX PRO 6000."""

from types import SimpleNamespace

import pytest

from halo.configs.sft import SFTScriptArguments
from scripts.benchmarks.lfm3.rtx_pro_6000 import comparison_flags


@pytest.mark.parametrize(
    ("length", "batch", "precision", "checkpoint"),
    [
        (1024, 1, "bf16", False),
        (1024, 14, "nvfp4-backward", False),
        (2048, 7, "nvfp4-backward", False),
        (4096, 3, "nvfp4-backward", False),
        (1025, 8, "compact-fp8", False),
        (2048, 1, "compact-fp8", False),
        (4096, 1, "compact-fp8", False),
        (8192, 1, "nvfp4-backward", False),
        (8192, 2, "nvfp4-backward", False),
        (16384, 1, "nvfp4-backward", False),
        (16384, 2, "nvfp4-backward", False),
        (32768, 1, "nvfp4-backward", False),
        (32768, 2, "compact-fp8", True),
        (65536, 1, "packed-int4", True),
        (65536, 2, "compact-fp8", True),
        (131072, 1, "compact-fp8", True),
    ],
)
def test_rtx_pro_6000_settings(length, batch, precision, checkpoint):
    flags = comparison_flags(length, batch)
    assert flags[flags.index("--precision") + 1] == precision
    assert "--gated-conv" in flags
    assert ("--checkpoint-attention" in flags) == checkpoint
    assert ("--fused-rms-norm" in flags) == (precision in ("packed-int4", "nvfp4-backward"))
    assert ("--fused-gate-up" in flags) == (
        precision == "compact-fp8" or (precision == "nvfp4-backward" and length * batch >= 12288)
    )
    if (length, batch) == (65536, 1):
        assert flags[flags.index("--checkpoint-conv-layers") + 1] == "8"
    else:
        assert "--checkpoint-conv-layers" not in flags
    if length >= 65536:
        assert flags[flags.index("--documents") + 1] == "4096"
    else:
        assert "--documents" not in flags
    if length * batch >= 8192 and precision != "nvfp4-backward":
        assert flags[flags.index("--head-attention") + 1] == "flex_attention"
    else:
        assert "--head-attention" not in flags
    if precision != "bf16":
        assert "--fused-loss" in flags
        assert flags[flags.index("--loss-chunk-multiplier") + 1] == "16"


@pytest.mark.parametrize(("length", "batch"), [(0, 1), (8192, -1)])
def test_rtx_pro_6000_requires_positive_shape(length, batch):
    with pytest.raises(ValueError, match="positive"):
        comparison_flags(length, batch)


@pytest.mark.parametrize(("length", "batch"), [(8192, 1), (4096, 3), (1024, 14), (32768, 1)])
def test_nvfp4_preset_matches_explicit_benchmark_flags(monkeypatch, length, batch):
    config = SimpleNamespace(
        max_length=length,
        per_device_train_batch_size=batch,
        use_liger_kernel=True,
        liger_kernel_config={"rms_norm": False, "cross_entropy": False},
    )
    args = SFTScriptArguments()
    monkeypatch.delenv("HALO_LFM3_NVFP4", raising=False)
    args.configure_lfm3_nvfp4(config)
    assert args.lfm3_precision is None and "fused_linear_cross_entropy" not in config.liger_kernel_config
    monkeypatch.setenv("HALO_LFM3_NVFP4", "1")
    args.configure_lfm3_nvfp4(config)
    flags = comparison_flags(length, batch)
    assert args.lfm3_precision == flags[flags.index("--precision") + 1]
    assert args.lfm3_loss_chunk_multiplier == int(flags[flags.index("--loss-chunk-multiplier") + 1])
    assert args.lfm3_fused_gate_up == ("--fused-gate-up" in flags)
    assert args.lfm3_fused_rms_norm and args.lfm3_gated_conv
    assert config.liger_kernel_config == {
        "rms_norm": False,
        "cross_entropy": False,
        "fused_linear_cross_entropy": True,
    }


def test_nvfp4_preset_rejects_conflicts(monkeypatch):
    monkeypatch.setenv("HALO_LFM3_NVFP4", "1")
    config = SimpleNamespace(use_liger_kernel=True, liger_kernel_config={"fused_linear_cross_entropy": False})
    with pytest.raises(ValueError, match="lfm3_precision"):
        SFTScriptArguments(lfm3_precision="compact-fp8").configure_lfm3_nvfp4(config)
    with pytest.raises(ValueError, match="fused linear cross-entropy"):
        SFTScriptArguments().configure_lfm3_nvfp4(config)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
