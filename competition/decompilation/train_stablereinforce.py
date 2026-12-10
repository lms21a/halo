#!/usr/bin/env python
"""Register the execution-verified decompilation environment and launch Halo Environmental GRPO."""

from __future__ import annotations

import sys
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from competition.decompilation.decompilation_env import register_decompilation_environment  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402

register_decompilation_environment()


if __name__ == "__main__":
    with_distributed_teardown(main)()
