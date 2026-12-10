#!/usr/bin/env python
"""Register the execution-verified decompilation environment, optional adapter warm-start, and launch Halo Env GRPO."""

from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from competition.decompilation.decompilation_env import register_decompilation_environment  # noqa: E402
from scripts.training.grpo import environmental as env_script  # noqa: E402

from halo.checkpoint.parallel.adapters import restore_adapters  # noqa: E402
from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from halo.runtime.ranks import is_global_main_process  # noqa: E402

logger = logging.getLogger(__name__)


def extract_init_adapter_arg(argv: list[str]) -> tuple[str | None, list[str]]:
    """Strip ``--init_adapter=<path>`` or ``--init_adapter <path>`` from ``argv`` ahead of HaloArgumentParser."""
    init_adapter: str | None = os.environ.get("HALO_INIT_ADAPTER") or None
    remaining: list[str] = []
    idx = 0
    while idx < len(argv):
        arg = argv[idx]
        if arg.startswith("--init_adapter="):
            init_adapter = arg.split("=", 1)[1].strip() or None
            idx += 1
        elif arg == "--init_adapter":
            if idx + 1 >= len(argv):
                raise ValueError("--init_adapter requires a checkpoint directory path")
            init_adapter = argv[idx + 1].strip() or None
            idx += 2
        else:
            remaining.append(arg)
            idx += 1
    return init_adapter, remaining


def install_adapter_warm_start(adapter_dir: str) -> None:
    """Wrap the environmental GRPO trainer class to load ``adapter_dir`` in bf16 before step 0 with fresh Adam state."""
    adapter_path = Path(adapter_dir)
    if not adapter_path.is_dir():
        raise FileNotFoundError(f"Warm-start adapter directory not found: {adapter_dir}")
    base_cls = env_script.DistributedAsyncEnvironmentalGRPOTrainer

    class _WarmStartEnvironmentalGRPOTrainer(base_cls):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            loaded = restore_adapters(str(adapter_path), self.model, is_cp_mode=self.parallelism_config.is_cp_mode)
            if loaded is None:
                raise RuntimeError(
                    f"Warm-start adapter checkpoint {adapter_dir!r} contained no adapter weights to restore."
                )
            if is_global_main_process():
                logger.info("Warm-started LoRA weights in-place from %s (fresh optimizer state, step 0)", loaded)

    env_script.DistributedAsyncEnvironmentalGRPOTrainer = _WarmStartEnvironmentalGRPOTrainer


def run() -> None:
    register_decompilation_environment()
    init_adapter, cleaned = extract_init_adapter_arg(sys.argv[1:])
    sys.argv = [sys.argv[0], *cleaned]
    if init_adapter:
        install_adapter_warm_start(init_adapter)
    env_script.main()


if __name__ == "__main__":
    with_distributed_teardown(run)()
