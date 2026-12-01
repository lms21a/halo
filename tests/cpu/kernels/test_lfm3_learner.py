"""Compare the learner primitives to independently evaluated PyTorch operations and per-document gradients."""

import pytest
import torch
import torch.nn.functional as F

from halo.kernels.lfm3_learner import causal_depthwise_conv, swiglu_down
from halo.models.families.lfm3 import _conv_layout
from halo.models.segment_markers import document_boundaries


@pytest.mark.parametrize("dtype", [torch.float64, torch.bfloat16])
def test_swiglu_product_recomputation(dtype):
    gen = torch.Generator().manual_seed(47)
    gate, up, weight, grad = [
        torch.randn(shape, dtype=dtype, generator=gen) for shape in ((2, 5, 16), (2, 5, 16), (8, 16), (2, 5, 8))
    ]
    inputs = [t.requires_grad_() for t in (gate, up, weight)]
    reference = F.linear(F.silu(gate) * up, weight)
    captured = []

    def record(tensor):
        captured.append(tensor.data_ptr())
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(record, lambda tensor: tensor):
        actual = swiglu_down(*inputs)
    assert captured == [gate.data_ptr(), up.data_ptr(), weight.data_ptr()]
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    for observed, expected in zip(
        torch.autograd.grad(actual, inputs, grad), torch.autograd.grad(reference, inputs, grad), strict=True
    ):
        torch.testing.assert_close(observed, expected, rtol=0, atol=0)


@pytest.mark.parametrize("use_bias", [True, False])
def test_width_seven_per_document_outputs_and_gradients(use_bias):
    gen = torch.Generator().manual_seed(19)
    # Consecutive one-token documents, repeated labels after a boundary, and different boundaries in each row.
    lengths = [[1, 1, 7, 2], [3, 5, 3]]
    seq_idx = torch.tensor([[4, 1, 4, 4, 4, 4, 4, 4, 4, 8, 8], [9, 9, 9, 2, 2, 2, 2, 2, 9, 9, 9]])
    x = torch.randn(2, 11, 3, dtype=torch.double, generator=gen).transpose(1, 2).requires_grad_()
    w = torch.randn(3, 7, dtype=torch.double, generator=gen).requires_grad_()
    bias = torch.randn(3, dtype=torch.double, generator=gen).requires_grad_() if use_bias else None
    grad = torch.randn(x.shape, dtype=x.dtype, generator=gen)
    args = [x, w] if bias is None else [x, w, bias]
    layout = _conv_layout(document_boundaries(seq_idx, 2, 11, x.device))
    out = causal_depthwise_conv(x, w, bias, layout)
    expected = torch.cat(
        [
            torch.cat(
                [F.conv1d(F.pad(doc, (6, 0)), w.unsqueeze(1), bias, groups=3) for doc in row.split(sizes, dim=-1)],
                dim=-1,
            )
            for row, sizes in zip(x.split(1), lengths, strict=True)
        ]
    )
    torch.testing.assert_close(out, expected, rtol=1e-12, atol=1e-12)
    for observed, reference in zip(
        torch.autograd.grad(out, args, grad), torch.autograd.grad(expected, args, grad), strict=True
    ):
        torch.testing.assert_close(observed, reference, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
