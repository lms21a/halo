"""SM120 workspace defaults preserve explicit PyTorch and CUDA configuration."""

import os

import pytest

from halo.kernels.lfm3.mlp_precision import configure_lfm3_matmul_workspace


@pytest.mark.parametrize(
    "override", [None, "CUBLASLT_WORKSPACE_SIZE", "TORCH_CUBLASLT_UNIFIED_WORKSPACE", "CUBLAS_WORKSPACE_CONFIG"]
)
def test_lfm3_workspace(monkeypatch, override):
    keys = ("CUBLASLT_WORKSPACE_SIZE", "TORCH_CUBLASLT_UNIFIED_WORKSPACE", "CUBLAS_WORKSPACE_CONFIG")
    for key in keys:
        monkeypatch.delenv(key, raising=False)
    if override:
        monkeypatch.setenv(override, "user-choice")
    configure_lfm3_matmul_workspace()
    configure_lfm3_matmul_workspace()
    configured = {key: os.environ[key] for key in keys if key in os.environ}
    expected = (
        {override: "user-choice"}
        if override
        else {"CUBLASLT_WORKSPACE_SIZE": "131072", "TORCH_CUBLASLT_UNIFIED_WORKSPACE": "0"}
    )
    assert configured == expected


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
