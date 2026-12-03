#!/usr/bin/env python
"""Exercise the LFM3 precision modes against BF16 through two updates at a partially filled Triton tile."""

from types import SimpleNamespace

import torch
from torch import nn
from torch.nn import functional as F

from halo.kernels.lfm3.mlp_precision import MODES, install_mlp_precision
from tests.common.harness import gpu_test_main
from tests.common.numerics import max_abs_rel_err


class _MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.w1 = nn.Linear(128, 256, bias=False)
        self.w3 = nn.Linear(128, 256, bias=False)
        self.w2 = nn.Linear(256, 128, bias=False)

    def forward(self, x):
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


def check_mode(mode):
    torch.manual_seed(42)
    mlp = _MLP().to(device="cuda", dtype=torch.bfloat16)
    conv = nn.Module()
    conv.in_proj = nn.Linear(128, 384, bias=False, device="cuda", dtype=torch.bfloat16)
    conv.out_proj = nn.Linear(128, 128, bias=False, device="cuda", dtype=torch.bfloat16)
    model = SimpleNamespace(
        config=SimpleNamespace(model_type="lfm3"),
        model=SimpleNamespace(layers=[SimpleNamespace(feed_forward=mlp, conv=conv)]),
    )
    parameters = tuple(mlp.parameters())
    state_keys = list(mlp.state_dict())
    install_mlp_precision(model, mode, 48)
    assert all(before is after for before, after in zip(parameters, mlp.parameters(), strict=True))
    assert list(mlp.state_dict()) == state_keys and all(p.grad is None for p in parameters)
    for _ in range(2):
        x = parameters[0].new_empty((1, 48, 128)).normal_().requires_grad_()
        expected = _MLP.forward(mlp, x)
        actual = mlp(x)
        upstream = torch.randn_like(actual)
        inputs = (x, *parameters)
        reference = torch.autograd.grad(expected, inputs, upstream)
        gradients = torch.autograd.grad(actual, inputs, upstream)
        if mode in ("int8-gates", "fp8-backward"):
            assert torch.equal(actual, expected)
        else:
            assert max_abs_rel_err(actual, expected) < 0.16
        assert any(not torch.equal(value, ref) for value, ref in zip(gradients, reference, strict=True))
        for value, ref in zip(gradients, reference, strict=True):
            assert max_abs_rel_err(value, ref) < 0.18
        if mode == "compact-block":
            proj = conv.in_proj
            projected = proj(x)
            expected_projection = F.linear(x, proj.weight)
            assert torch.equal(projected, expected_projection)
            dy = torch.randn_like(projected)
            actual_grad = torch.autograd.grad(projected, (x, proj.weight), dy)
            exact_grad = torch.autograd.grad(expected_projection, (x, proj.weight), dy)
            for value, ref in zip(actual_grad, exact_grad, strict=True):
                assert not torch.equal(value, ref) and max_abs_rel_err(value, ref) < 0.12
        with torch.no_grad():
            for p, grad in zip(parameters, gradients[1:], strict=True):
                p.add_(grad, alpha=-0.02)
    try:
        mlp(x[:, :-1])
    except ValueError as exc:
        assert "packed batch" in str(exc)
    else:
        raise AssertionError("A short pack ran with an unwarmed shape")


def check_recomputed_gates():
    layers = [SimpleNamespace(feed_forward=_MLP().to(device="cuda", dtype=torch.bfloat16)) for _ in range(3)]
    model = SimpleNamespace(config=SimpleNamespace(model_type="lfm3"), model=SimpleNamespace(layers=layers))
    x = torch.randn((1, 48, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn_like(x)
    parameters = (x, *(weight for layer in layers for weight in layer.feed_forward.parameters()))

    def evaluate(retain_layers):
        install_mlp_precision(model, "compact-fp8", 48, retain_layers=retain_layers)
        hidden = x
        buffer_bytes = []
        for layer in layers:
            hidden = layer.feed_forward(hidden)
            # Exclude the three parameter references, which are already resident.
            buffer_bytes.append(sum(t.numel() * t.element_size() for t in hidden.grad_fn.saved_tensors[3:]))
        return (hidden, *torch.autograd.grad(hidden, parameters, grad)), buffer_bytes

    expected, full = evaluate(None)
    for keep in (0, 1, 2, 3):
        actual, sizes = evaluate(keep)
        assert sum(size == ref for size, ref in zip(sizes, full, strict=True)) == keep
        assert all(size <= ref for size, ref in zip(sizes, full, strict=True))
        assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))


@gpu_test_main(exact_world_size=1, prefix="lfm3_precision", process_group=False, partial_state=False)
def run(ctx):
    for mode in MODES:
        check_mode(mode)
    check_recomputed_gates()
    return {"checks": {**dict.fromkeys(MODES, True), "recomputed_gates": True}}


if __name__ == "__main__":
    run()
