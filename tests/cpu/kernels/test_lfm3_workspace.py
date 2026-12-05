"""SM120 workspace defaults preserve explicit PyTorch and CUDA configuration."""

import os

import pytest

from halo.kernels.lfm3.mlp_precision import configure_lfm3_matmul_workspace


@pytest.mark.parametrize(
    "override", [None, "CUBLASLT_WORKSPACE_SIZE", "TORCH_CUBLASLT_UNIFIED_WORKSPACE", "CUBLAS_WORKSPACE_CONFIG"]
)
def test_lfm3_workspace(monkeypatch, override):
    monkeypatch.setattr(os, "environ", {})
    if override:
        monkeypatch.setenv(override, "user-choice")
    configure_lfm3_matmul_workspace()
    configure_lfm3_matmul_workspace()
    expected = (
        {override: "user-choice"}
        if override
        else {"CUBLASLT_WORKSPACE_SIZE": "131072", "TORCH_CUBLASLT_UNIFIED_WORKSPACE": "0"}
    )
    assert os.environ == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
