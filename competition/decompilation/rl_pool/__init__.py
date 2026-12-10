"""Expanded GCC-only Stage 3-5 training functions for online RL decompilation."""

from __future__ import annotations

from competition.decompilation.rl_pool import (
    rl_grids,
    rl_numeric,
    rl_optimization,
    rl_ordering,
    rl_records,
    rl_representation,
    rl_sequences,
    rl_signal,
    rl_states,
    rl_text,
)

MODULES = (
    rl_optimization,
    rl_grids,
    rl_records,
    rl_states,
    rl_ordering,
    rl_sequences,
    rl_signal,
    rl_numeric,
    rl_representation,
    rl_text,
)


def all_items():
    return [item for module in MODULES for item in module.items()]
