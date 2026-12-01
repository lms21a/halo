#!/usr/bin/env python
"""BF16 learner gradients and document isolation through a width-seven native HF LFM3 on one GPU."""

import inspect

import torch
import torch.nn.functional as F

from halo.kernels.lfm3_learner import swiglu_down
from halo.model_loading.model_preparation import apply_family_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import build_tiny_lfm3


def _product_gradients():
    gen = torch.Generator(device="cuda").manual_seed(173)
    gate, up, weight = [
        torch.randn(shape, dtype=torch.bfloat16, device="cuda", generator=gen).requires_grad_()
        for shape in ((2, 32, 192), (2, 32, 192), (128, 192))
    ]
    reference = F.linear(F.silu(gate) * up, weight)
    actual = swiglu_down(gate, up, weight)
    grad = torch.randn(actual.shape, device="cuda", dtype=actual.dtype, generator=gen)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    inputs = gate, up, weight
    for observed, expected in zip(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(reference, inputs, grad), strict=True
    ):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def _norm_gradients():
    model = build_tiny_lfm3().cuda().train()
    apply_family_patches(model.config, "eager")
    norm = model.model.layers[0].operator_norm
    x = torch.linspace(-2, 3, 32 * 128, device="cuda").reshape(1, 32, 128).bfloat16().requires_grad_()
    grad = torch.cos(x.float()).detach().bfloat16()
    with torch.autocast("cuda", dtype=torch.bfloat16):
        reference = inspect.unwrap(type(norm).forward)(norm, x)
        output = norm(x)
    torch.testing.assert_close(output, reference, rtol=0, atol=0)
    for observed, expected in zip(
        torch.autograd.grad(output, (x, norm.weight), grad),
        torch.autograd.grad(reference, (x, norm.weight), grad),
        strict=True,
    ):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def _packed_decoder():
    model = build_tiny_lfm3().cuda().train()
    apply_family_patches(model.config, "eager")
    ids = torch.tensor([[11, 12, 15, 19, 23, 25, 29, 31]], device="cuda")
    positions = torch.tensor([[0, 1, 2, 0, 0, 1, 2, 3]], device="cuda")
    embeds = model.model.embed_tokens(ids).detach().requires_grad_()
    logits = model(inputs_embeds=embeds, position_ids=positions, use_cache=False).logits
    changed = embeds.detach().clone()
    changed[:, :4] *= -2
    with torch.no_grad():
        other = model(inputs_embeds=changed, position_ids=positions, use_cache=False).logits
    torch.testing.assert_close(logits[:, 4:], other[:, 4:], rtol=0, atol=0)
    embed_grad = torch.autograd.grad(logits[:, 4:, 7].sum(), embeds)[0]
    assert embed_grad[:, :4].count_nonzero() == 0 and embed_grad[:, 4:].count_nonzero() > 0


@gpu_test_main(exact_world_size=1, prefix="lfm3_dense_learner", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    record_check(checks, "bf16_product_outputs_and_gradients", _product_gradients)
    record_check(checks, "bf16_rmsnorm_outputs_and_gradients", _norm_gradients)
    record_check(checks, "packed_document_logits_and_input_gradients", _packed_decoder)
    return {"checks": checks}


if __name__ == "__main__":
    run()
