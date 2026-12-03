#!/usr/bin/env python
"""Tiled CUDA updates, pinned moment storage, and exact continuation after an optimizer.pt reload."""

from copy import deepcopy
from pathlib import Path

import torch

from halo.optimizers.offloaded_adamw import OffloadedAdamW
from tests.common.harness import gpu_test_main
from tests.common.optimizer_state import assert_optimizer_state_bit_exact


@gpu_test_main(exact_world_size=1, prefix="offloaded_adamw", partial_state=False)
def run(ctx) -> dict:
    generator = torch.Generator(device="cuda").manual_seed(481)
    reference = torch.nn.ParameterList(
        torch.nn.Parameter(torch.randn(n, device="cuda", dtype=dtype, generator=generator))
        for n, dtype in ((65539, torch.bfloat16), (32769, torch.float32), (37, torch.bfloat16))
    )
    actual = deepcopy(reference)
    resident = torch.optim.AdamW(reference.parameters(), fused=True, lr=0.0025, weight_decay=0.15)
    offloaded = OffloadedAdamW(actual.parameters(), chunk_bytes=4096, lr=0.0025, weight_decay=0.15)
    for step in range(7):
        for i, (expected, observed) in enumerate(zip(reference, actual, strict=True)):
            gradient = torch.randn(expected.shape, device="cuda", dtype=expected.dtype, generator=generator)
            expected.grad = None if i == 2 and step % 2 == 0 else gradient
            observed.grad = None if expected.grad is None else expected.grad.clone()
        resident.step()
        before = torch.cuda.memory_allocated()
        offloaded.step()
        if step == 0:
            resident_moment_bytes = sum(2 * p.nbytes for p in actual if p.grad is not None)
            assert torch.cuda.memory_allocated() - before < resident_moment_bytes
        assert all(torch.equal(left, right) for left, right in zip(reference, actual, strict=True))
        assert_optimizer_state_bit_exact(resident.state_dict(), offloaded.state_dict())
        if step >= 3:
            host_bytes = sum(
                state["exp_avg"].nbytes * 2
                for state in offloaded.state.values()
                if state["exp_avg"].device.type == "cpu"
            )
            expected_bytes = 2 * actual[0].nbytes if step < 5 else 0
            assert host_bytes == expected_bytes
        for state in offloaded.state.values():
            for key in ("exp_avg", "exp_avg_sq"):
                assert state[key].device.type == state["step"].device.type
                if state[key].device.type == "cpu":
                    assert state[key].is_pinned()
                elif step < 3:
                    raise AssertionError("Unlimited budget must keep every moment on the host")
        if step in (2, 4):
            path = Path(ctx.output_dir) / "optimizer.pt"
            torch.save(offloaded.state_dict(), path)
            budget = 2 * actual[0].nbytes if step == 2 else 0
            offloaded = OffloadedAdamW(actual.parameters(), chunk_bytes=8192, offload_bytes=budget)
            offloaded.load_state_dict(torch.load(path, weights_only=True, map_location="cpu"))
    return {"checks": {"stock_fused_updates": True, "pinned_moments": True, "exact_resume": True}}


if __name__ == "__main__":
    run()
