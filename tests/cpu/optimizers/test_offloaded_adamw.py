#!/usr/bin/env python
"""CPU checks for stock AdamW checkpoint compatibility, group selection and rejection before a step."""

from copy import deepcopy
from types import SimpleNamespace

import pytest
import torch

from halo.optimizers.offloaded_adamw import OffloadedAdamW, offloaded_adamw_optimizer_from_args
from halo.trainers.construction.optimizer_selection import build_optimizer, resolve_bf16_optimizer
from tests.common.optimizer_state import assert_optimizer_state_bit_exact


def test_registry_builds_decay_and_scheduler_groups():
    model = torch.nn.Linear(5, 3)
    args = SimpleNamespace(
        optim="offloaded_adamw",
        bf16=True,
        learning_rate=0.003,
        adam_beta1=0.87,
        adam_beta2=0.96,
        adam_epsilon=1e-6,
        weight_decay=0.15,
    )
    config = SimpleNamespace(bf16_optimizer=None)
    use_sr = resolve_bf16_optimizer(None, config, args, replicated_ddp=False)
    optimizer = build_optimizer(
        model,
        args,
        ["weight"],
        bf16_optimizer=use_sr,
        config=config,
        has_ep_layers=False,
        get_optimizer_cls_and_kwargs=None,
    )
    decay, no_decay = optimizer.param_groups
    assert isinstance(optimizer, OffloadedAdamW)
    assert decay["param_names"] == ["weight"] and no_decay["param_names"] == ["bias"]
    assert decay["weight_decay"] == 0.15 and no_decay["weight_decay"] == 0.0
    assert decay["betas"] == (0.87, 0.96) and decay["eps"] == 1e-6 and decay["lr"] == 0.003


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_reload_stock_and_offloaded_checkpoints(dtype, tmp_path):
    weights = torch.linspace(-1, 1, 137, dtype=dtype)
    reference = torch.nn.Parameter(weights.clone())
    actual = torch.nn.Parameter(weights.clone())
    resident = torch.optim.AdamW([reference], fused=True, lr=0.0013, weight_decay=0.11)
    offloaded = OffloadedAdamW([actual], lr=0.0013, weight_decay=0.11, chunk_bytes=64)
    generator = torch.Generator().manual_seed(128)
    for step in range(4):
        gradient = torch.randn(weights.shape, generator=generator, dtype=dtype)
        reference.grad = gradient.clone()
        actual.grad = gradient.clone()
        resident.step()
        offloaded.step()
        assert torch.equal(reference, actual)
        assert_optimizer_state_bit_exact(resident.state_dict(), offloaded.state_dict())
        if step in (0, 2):
            path = tmp_path / "optimizer.pt"
            torch.save((resident if step == 0 else offloaded).state_dict(), path)
            offloaded = OffloadedAdamW([actual], lr=3, chunk_bytes=128)
            offloaded.load_state_dict(torch.load(path, weights_only=True))
            assert offloaded.param_groups[0]["lr"] == 0.0013


def test_resume_validates_state_before_replacing_live_moments():
    param = torch.nn.Parameter(torch.ones(5))
    optimizer = OffloadedAdamW([param])
    param.grad = torch.arange(5, dtype=torch.float32)
    optimizer.step()
    saved = deepcopy(optimizer.state_dict())
    damaged = deepcopy(saved)
    damaged["state"][0]["exp_avg_sq"] = torch.zeros(4)
    with pytest.raises(ValueError, match="shape or dtype"):
        optimizer.load_state_dict(damaged)
    assert_optimizer_state_bit_exact(saved, optimizer.state_dict())


def test_checkpoint_hooks_see_saved_and_restored_moments():
    param = torch.nn.Parameter(torch.ones(5))
    optimizer = OffloadedAdamW([param])
    param.grad = torch.arange(5, dtype=torch.float32)
    optimizer.step()
    saved = deepcopy(optimizer.state_dict())
    other = OffloadedAdamW([param])
    seen = []

    def check_incoming(opt, incoming):
        assert_optimizer_state_bit_exact(saved, incoming)
        seen.append("pre")

    def check_restored(opt):
        assert_optimizer_state_bit_exact(saved, opt.state_dict())
        seen.append("post")

    other.register_load_state_dict_pre_hook(check_incoming)
    other.register_load_state_dict_post_hook(check_restored)
    other.load_state_dict(saved)
    assert seen == ["pre", "post"]


def test_host_budget_and_invalid_optimizer_option():
    model = torch.nn.Linear(3, 2)
    args = SimpleNamespace(
        learning_rate=0.003,
        adam_beta1=0.9,
        adam_beta2=0.999,
        adam_epsilon=1e-8,
        weight_decay=0.0,
        optim_args="offload_gib=0",
    )
    opt = offloaded_adamw_optimizer_from_args(model, args, ["weight"])
    model(torch.ones(3)).sum().backward()
    opt.step()
    assert not opt._slots
    args.optim_args = "offload_gib=-1"
    with pytest.raises(ValueError, match="offload_gib"):
        offloaded_adamw_optimizer_from_args(model, args, ["weight"])


def test_sparse_gradient_is_rejected_before_updating_other_weights():
    first = torch.nn.Parameter(torch.ones(5))
    sparse = torch.nn.Parameter(torch.ones(5))
    optimizer = OffloadedAdamW([first, sparse])
    first.grad = torch.ones_like(first)
    sparse.grad = torch.sparse_coo_tensor([[1]], [1.0], sparse.shape)
    with pytest.raises(ValueError, match="dense gradients"):
        optimizer.step()
    assert not optimizer.state and torch.equal(first, torch.ones_like(first))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
