#!/usr/bin/env python
"""Exercise the LFM3 precision modes against BF16 through two updates at a partially filled Triton tile."""

from types import SimpleNamespace
from unittest.mock import patch

import torch
from liger_kernel.ops.rms_norm import rms_norm_backward
from liger_kernel.ops.utils import calculate_settings
from torch import nn
from torch.nn import functional as F

from halo.kernels.lfm3 import compact_mlp, nvfp4, tensor_fp8
from halo.kernels.lfm3.ada.rms_norm import _packed_norm_grad, install_packed_rms_norm, lfm3_rms_norm
from halo.kernels.lfm3.ada.swiglu import PackedSwiGLU, packed_swiglu_scales
from halo.kernels.lfm3.ada.vocabulary import VocabularyLoss
from halo.kernels.lfm3.mlp_precision import MODES, install_mlp_precision
from halo.kernels.lfm3.packed_attention import _FusedHeadGate, _FusedQKVProjNormRopeGate
from halo.kernels.lfm3.residual_norm import _AddResidualNorm, _ResidualNorm, _SandwichFinalNorm, _SandwichResidualNorm
from halo.kernels.lfm3.short_conv import _GatedFilter, _NVFP4InProjGatedFilter
from halo.kernels.lfm3.tensor_fp8 import backward_weight, backward_weight_pair
from halo.kernels.lfm3_rope import apply_lfm3_rotary_bthd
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
    tokens = 128 if mode in ("packed-int4", "nvfp4-backward", "nvfp4-mlp") else 48
    install_mlp_precision(model, mode, tokens)
    assert all(before is after for before, after in zip(parameters, mlp.parameters(), strict=True))
    assert list(mlp.state_dict()) == state_keys and all(p.grad is None for p in parameters)
    for _ in range(2):
        batch = 2 if mode == "nvfp4-mlp" else 1
        x = parameters[0].new_empty((batch, tokens // batch, 128)).normal_().requires_grad_()
        expected = _MLP.forward(mlp, x)
        actual = mlp(x)
        upstream = torch.randn_like(actual)
        if mode in ("nvfp4-backward", "nvfp4-mlp"):
            # This mode uses gradient scales for the token-mean causal LM loss at 8K and above.
            upstream = upstream / 8192
        inputs = (x, *parameters)
        reference = torch.autograd.grad(expected, inputs, upstream)
        gradients = torch.autograd.grad(actual, inputs, upstream)
        if mode in ("int8-gates", "fp8-backward"):
            assert torch.equal(actual, expected)
        else:
            assert max_abs_rel_err(actual, expected) < 0.16
        assert any(not torch.equal(value, ref) for value, ref in zip(gradients, reference, strict=True))
        mlp_grad_limit = 0.23 if mode in ("nvfp4-backward", "nvfp4-mlp") else 0.18
        for value, ref in zip(gradients, reference, strict=True):
            assert max_abs_rel_err(value, ref) < mlp_grad_limit
        if mode == "nvfp4-mlp":
            assert "forward" not in vars(conv.in_proj) and "forward" not in vars(conv.out_proj)
        if mode in ("compact-block", "nvfp4-backward"):
            proj = conv.in_proj
            projected = proj(x)
            expected_projection = F.linear(x, proj.weight)
            assert torch.equal(projected, expected_projection)
            dy = torch.randn_like(projected)
            if mode == "nvfp4-backward":
                dy = dy / 8192
            actual_grad = torch.autograd.grad(projected, (x, proj.weight), dy)
            exact_grad = torch.autograd.grad(expected_projection, (x, proj.weight), dy)
            conv_grad_limit = 0.18 if mode == "nvfp4-backward" else 0.12
            for value, ref in zip(actual_grad, exact_grad, strict=True):
                assert not torch.equal(value, ref) and max_abs_rel_err(value, ref) < conv_grad_limit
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


def check_direct_weight_pack():
    torch.manual_seed(24)
    gate = torch.randn((256, 144), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    up = (torch.randn_like(gate) * 8).requires_grad_()

    def concat_pack(g, u):
        return backward_weight(torch.cat((g, u)))

    for g, u in ((gate, up), (up, gate), (gate * 0, up * 0)):
        packed, scale = backward_weight_pair(g, u)
        expected, ref_scale = concat_pack(g, u)
        assert torch.equal(packed.view(torch.uint8), expected.view(torch.uint8)) and torch.equal(scale, ref_scale)
    for v in (float("nan"), float("inf")):
        assert backward_weight_pair(gate, torch.full_like(up, v))[1].isnan().all()
    x = torch.randn((1, 64, 144), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    down = torch.randn((144, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy = torch.randn_like(x)
    for retain in (True, False):

        def evaluate():
            out = compact_mlp.compact_swiglu(x, gate, up, down, retain=retain)
            return (out, *torch.autograd.grad(out, (x, gate, up, down), dy))

        with patch.object(compact_mlp, "backward_weight_pair", concat_pack):
            expected = evaluate()
        assert all(torch.equal(a, b) for a, b in zip(evaluate(), expected, strict=True))


def check_fused_gate_up():
    # A partially filled token tile, two gate-scale groups and both supported K tile sizes.
    for hidden in (128, 144):
        x = torch.randn((1, 48, hidden), device="cuda", dtype=torch.bfloat16, requires_grad=True)
        gate = (torch.randn((256, hidden), device="cuda", dtype=x.dtype) * 0.02).requires_grad_()
        up = torch.randn_like(gate).mul_(0.02).requires_grad_()
        down = torch.randn_like(gate.T.contiguous()).mul_(0.02).requires_grad_()
        dy = torch.randn_like(x)

        def evaluate(fused, retain):
            out = compact_mlp.compact_swiglu(x, gate, up, down, retain=retain, fused_gate_up=fused)
            return (out, *torch.autograd.grad(out, (x, gate, up, down), dy))

        original = evaluate(False, True)
        actual = evaluate(True, True)
        recomputed = evaluate(True, False)
        for candidate, rebuilt, ref in zip(actual, recomputed, original, strict=True):
            assert torch.equal(candidate, rebuilt)
            assert (candidate.float() - ref.float()).norm() < 0.04 * ref.float().norm()


def check_packed_norm(fused_rows=False):
    class Lfm3RMSNorm(nn.Module):
        def __init__(self, width):
            super().__init__()
            self.weight = nn.Parameter(torch.randn(width, device="cuda", dtype=torch.bfloat16))
            self.variance_epsilon = 1e-6

        def forward(self, x):
            states = x.float()
            return self.weight * (
                states * torch.rsqrt(states.square().mean(-1, keepdim=True) + self.variance_epsilon)
            ).to(x.dtype)

    model = nn.Module()
    model.config = SimpleNamespace(model_type="lfm3", num_attention_heads=4, num_key_value_heads=2)
    model.q_norm, model.k_norm, model.ffn_norm = Lfm3RMSNorm(128), Lfm3RMSNorm(128), Lfm3RMSNorm(2048)
    install_packed_rms_norm(model, 128, fused_rows=fused_rows)
    for module, heads in ((model.q_norm, 4), (model.k_norm, 2), (model.ffn_norm, 1)):
        x = module.weight.new_empty((1, 128, heads, module.weight.numel())).normal_().requires_grad_()
        expected = Lfm3RMSNorm.forward(module, x)
        result = module(x)
        assert torch.equal(result, expected)
        upstream = torch.randn_like(result)
        inputs = (x, module.weight)
        for actual, ref in zip(
            torch.autograd.grad(result, inputs, upstream), torch.autograd.grad(expected, inputs, upstream), strict=True
        ):
            assert max_abs_rel_err(actual, ref) < 0.02
        with torch.no_grad():
            assert torch.equal(module(x[:, :1]), Lfm3RMSNorm.forward(module, x[:, :1]))


def check_strided_heads_and_residual():
    # Both slices share their token stride but only the key starts at a nonzero storage offset.
    packed = torch.randn((1, 128, 3088), device="cuda", dtype=torch.bfloat16)
    for offset, heads in ((0, 16), (2048, 4)):
        x = packed[..., offset : offset + heads * 128].view(1, 128, heads, 128).detach().requires_grad_()
        compact = x.detach().contiguous().requires_grad_()
        weight = torch.randn(128, device=x.device, dtype=x.dtype, requires_grad=True)
        grad = torch.randn_like(compact)
        y = lfm3_rms_norm(x, weight, 1.0e-6, fused_rows=True)
        ref = lfm3_rms_norm(compact, weight, 1.0e-6, fused_rows=True)
        assert torch.equal(y, ref)
        assert all(
            torch.equal(a, b)
            for a, b in zip(
                torch.autograd.grad(y, (x, weight), grad),
                torch.autograd.grad(ref, (compact, weight), grad),
                strict=True,
            )
        )
    x = torch.randn((1, 512, 2048), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    weight = torch.randn(2048, device=x.device, dtype=x.dtype, requires_grad=True)
    residual, y = _ResidualNorm.apply(x, weight, 1.0e-6)
    ref = lfm3_rms_norm(x, weight, 1.0e-6, fused_rows=True)
    assert torch.equal(ref, y) and torch.equal(residual, x)
    # Exercise non-contiguous incoming gradients as well as cancellation in the BF16 sum.
    skip_grad = torch.randn((1, 2048, 512), device=x.device, dtype=x.dtype).transpose(1, 2)
    norm_grad = torch.randn_like(skip_grad)
    dx, dw = torch.autograd.grad(ref, (x, weight), norm_grad)
    actual_dx, actual_dw = torch.autograd.grad((residual, y), (x, weight), (skip_grad, norm_grad))
    assert torch.equal(actual_dx, dx + skip_grad) and torch.equal(actual_dw, dw)


def check_nvfp4_pack():
    # The oracle compares directly with E2M1 midpoints and checks the cuBLAS swizzle independently.
    x = torch.randn((256, 256), device="cuda", dtype=torch.bfloat16)
    x[0, :4] = x.new_tensor([0.0, -0.0, 0.75, -1.75])
    raw, scales = nvfp4.pack_transposed(x)
    blocks = x.T.contiguous().float().reshape(256, 16, 16)
    scale = (blocks.abs().amax(-1) / 6.0).clamp(2.0**-9, 448.0).to(torch.float8_e4m3fn)
    expected_scales = scale.view(torch.uint8).reshape(2, 4, 32, 4, 4).permute(0, 3, 2, 1, 4)
    assert torch.equal(scales.view(torch.uint8), expected_scales.reshape(-1))
    magnitude = blocks.abs()
    divisor = scale.float().unsqueeze(-1)
    code = torch.zeros_like(blocks, dtype=torch.uint8)
    for index, midpoint in enumerate((0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)):
        boundary = divisor * midpoint
        code += magnitude.ge(boundary) if index % 2 else magnitude.gt(boundary)
    code |= torch.signbit(blocks).to(torch.uint8) << 3
    flat = code.reshape(256, 256)
    assert torch.equal(raw, flat[:, ::2] | (flat[:, 1::2] << 4))
    packed = (raw, scales)
    identity = nvfp4.pack_transposed(torch.eye(256, device=x.device, dtype=x.dtype))
    base = nvfp4.matmul(packed, identity)
    gradient_scale = x.new_tensor([1.0 / 65536.0], dtype=torch.float32)
    for multiplier in (1.0, 1.0 / 64.0):
        gate_scale = x.new_tensor([multiplier], dtype=torch.float32)
        actual = nvfp4.scaled_product(packed, identity, gradient_scale, gate_scale)
        assert torch.equal(actual, base * (multiplier / 65536.0))


def check_joined_gate_up():
    torch.manual_seed(127)

    def sample(shape, scale):
        return (torch.randn(shape, device="cuda", dtype=torch.bfloat16) * scale).requires_grad_()

    x = sample((1, 512, 256), 1.0)
    gate = sample((384, 256), 0.035)
    up = sample((384, 256), 0.014)
    down = sample((256, 384), 0.024)
    inputs = (x, gate, up, down)
    scales = packed_swiglu_scales(gate, use_nvfp4=True)
    grad = torch.randn_like(x) / 8192
    reference = PackedSwiGLU.apply(*inputs, *scales, True, False)
    joined = PackedSwiGLU.apply(*inputs, *scales, True, True)
    assert torch.equal(joined, reference)
    for a, b in zip(
        torch.autograd.grad(joined, inputs, grad), torch.autograd.grad(reference, inputs, grad), strict=True
    ):
        assert torch.equal(a, b)


def check_mlp_gradient_packing():
    # Each block contains a signed zero, E2M1 midpoints, and a maximum that selects its E4M3 scale.
    device = torch.device("cuda")
    scales = torch.arange(1, 127, device=device, dtype=torch.uint8).view(torch.float8_e4m3fn).float()
    levels = torch.tensor(
        [0.0, -0.0, 0.25, -0.25, 0.75, -0.75, 1.25, -1.25, 1.75, -1.75, 2.5, -2.5, 3.5, -3.5, 5.0, 6.0],
        device=device,
    )
    groups = (scales[:, None] * levels).bfloat16()
    offset = torch.arange(1024, device=device) % groups.size(0)
    x = groups[offset].reshape(128, 128).T.contiguous()
    for multiplier in (1.0, 65536.0):
        data = x / multiplier
        scale = tensor_fp8.tensor_scale(data) * 32.0
        (row, _), (cols, block_scales) = nvfp4.pack_mixed(data, scale, multiplier)
        (expected_row, _), _ = tensor_fp8.quantize(data, scale=scale)
        expected_cols, expected_scales = nvfp4.pack_transposed(data, multiplier)
        assert torch.equal(row.view(torch.uint8), expected_row.view(torch.uint8))
        assert torch.equal(cols, expected_cols)
        assert torch.equal(block_scales.view(torch.uint8), expected_scales.view(torch.uint8))


def check_rms_norm_output_writes():
    # The last row is partial in the blocked launch. A NaN sentry exposes any unwritten dX element.
    for rows, width in ((129, 2048), (32769, 128)):
        x = torch.randn(rows, width, dtype=torch.bfloat16, device="cuda")
        weight = torch.randn_like(x[0])
        upstream = torch.randn_like(x)
        saved = upstream.clone()
        rstd = torch.rsqrt(x.float().square().mean(-1) + 1e-6)
        block, warps = calculate_settings(width)
        expected = rms_norm_backward(upstream, x, weight, rstd, 0.0, 0, block, warps, False, None)
        _packed_norm_grad(upstream, x, weight, rstd)
        empty_like = torch.empty_like
        with (
            patch.object(torch, "zeros_like", side_effect=AssertionError("dX was cleared")),
            patch.object(torch, "empty_like", side_effect=lambda t: empty_like(t).fill_(float("nan"))),
        ):
            dx, dw = _packed_norm_grad(upstream, x, weight, rstd)
        assert torch.equal(upstream, saved) and dx.data_ptr() != upstream.data_ptr()
        torch.testing.assert_close(dx, expected[0], atol=0, rtol=0.008)
        assert (dw.float() - expected[1].float()).norm() <= 0.004 * expected[1].float().norm()


def check_vocabulary_chunk_boundaries():
    # Unequal activation ranges expose per-chunk FP8 scales; 4,608 tokens also exercise a partial last chunk.
    x = torch.randn(4608, 256, device="cuda", dtype=torch.bfloat16)
    x[1024:2048] *= 0.25
    x[2048:3072] *= 1.75
    w = torch.randn(2304, 256, device=x.device, dtype=x.dtype) * 0.027
    labels = torch.randint(w.size(0), (x.size(0),), device=x.device)
    labels[::7] = -100
    labels[1023:1026] = -100
    labels[4095:4099] = -100
    xf, wf = x.float().requires_grad_(), w.float().requires_grad_()
    logits = xf @ wf.T
    expected = F.cross_entropy(logits, labels)
    expected_dx, expected_dw = torch.autograd.grad(expected, (xf, wf))
    x.requires_grad_()
    w.requires_grad_()
    loss, _ = VocabularyLoss.apply(x, w, labels, False, None, True)
    dx, dw = torch.autograd.grad(loss, (x, w))
    torch.testing.assert_close(loss, expected, atol=0.02, rtol=0)
    assert dx[labels == -100].count_nonzero() == 0
    assert (dx.float() - expected_dx).norm() < 0.16 * expected_dx.norm()
    assert (dw.float() - expected_dw).norm() < 0.16 * expected_dw.norm()


def check_ada_vocabulary():
    # More than one vocabulary tile, a masked target, and a non-unit upstream loss gradient.
    x = torch.randn(256, 256, device="cuda", dtype=torch.bfloat16)
    w = torch.randn(2048, 256, device="cuda", dtype=x.dtype) * 0.03
    x.requires_grad_()
    w.requires_grad_()
    labels = torch.randint(w.size(0), (x.size(0),), device=x.device)
    labels[::11] = -100
    baseline = F.cross_entropy(x.float() @ w.float().T, labels)
    expected = torch.autograd.grad(0.375 * baseline, (x, w))
    for block_scaling in (False, True):
        loss, _ = VocabularyLoss.apply(x, w, labels, block_scaling, None)
        torch.testing.assert_close(loss, baseline, atol=0.02, rtol=0)
        for actual, ref in zip(torch.autograd.grad(0.375 * loss, (x, w)), expected, strict=True):
            assert (actual.float() - ref.float()).norm() < 0.08 * ref.float().norm()
    if torch.cuda.get_device_capability() == (12, 0):
        fp8_loss, fp8_accuracy = VocabularyLoss.apply(x, w, labels, False, None)
        packed_loss, packed_accuracy = VocabularyLoss.apply(x, w, labels, False, None, True)
        assert torch.equal(fp8_loss, packed_loss) and torch.equal(fp8_accuracy, packed_accuracy)
        packed_dx, packed_dw = torch.autograd.grad(packed_loss * 0.375, (x, w))
        assert (packed_dx.float() - expected[0].float()).norm() < 0.16 * expected[0].float().norm()
        assert (packed_dw.float() - expected[1].float()).norm() < 0.16 * expected[1].float().norm()
    labels[1::7] = 0
    loss, accuracy = VocabularyLoss.apply(x, torch.zeros_like(w), labels, True, None)
    torch.testing.assert_close(accuracy, (labels == 0).sum() / (labels != -100).sum())
    torch.testing.assert_close(loss, loss.new_tensor(w.size(0)).log())


def check_sandwich_and_attention_fusions():
    torch.manual_seed(17)
    a = torch.randn((1, 256, 2048), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    b = torch.randn((1, 256, 2048), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wp = torch.randn(2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wn = torch.randn(2048, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    ds = torch.randn_like(a)
    dy = torch.randn_like(a)

    post_ref = lfm3_rms_norm(a, wp, 1e-6, fused_rows=True)
    sum_ref, y_ref = _AddResidualNorm.apply(post_ref, b, wn, 1e-6)
    grads_ref = torch.autograd.grad((sum_ref, y_ref), (a, b, wp, wn), (ds, dy))
    sum_f, y_f = _SandwichResidualNorm.apply(a, b, wp, 1e-6, wn, 1e-6)
    grads_f = torch.autograd.grad((sum_f, y_f), (a, b, wp, wn), (ds, dy))
    assert torch.equal(sum_f, sum_ref) and torch.equal(y_f, y_ref)
    for gf, gr in zip(grads_f, grads_ref, strict=True):
        assert (gf.float() - gr.float()).norm() < 1e-4 * gr.float().norm()

    post_ref2 = lfm3_rms_norm(a, wp, 1e-6, fused_rows=True)
    y_fin_ref = lfm3_rms_norm(post_ref2 + b, wn, 1e-6, fused_rows=True)
    g_fin_ref = torch.autograd.grad(y_fin_ref, (a, b, wp, wn), dy)
    y_fin_f = _SandwichFinalNorm.apply(a, b, wp, 1e-6, wn, 1e-6)
    g_fin_f = torch.autograd.grad(y_fin_f, (a, b, wp, wn), dy)
    assert torch.equal(y_fin_f, y_fin_ref)
    for gf, gr in zip(g_fin_f, g_fin_ref, strict=True):
        assert (gf.float() - gr.float()).norm() < 1e-4 * gr.float().norm()

    x_g = torch.randn((256, 16, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    gate = torch.randn((1, 256, 16), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    dy_g = torch.randn((1, 256, 2048), device="cuda", dtype=torch.bfloat16)
    ref_g = (x_g * torch.sigmoid(gate.float()).to(x_g.dtype).squeeze(0).unsqueeze(-1)).reshape(1, 256, 2048)
    g_ref = torch.autograd.grad(ref_g, (x_g, gate), dy_g)
    actual_g = _FusedHeadGate.apply(x_g, gate)
    g_act = torch.autograd.grad(actual_g, (x_g, gate), dy_g)
    assert torch.equal(actual_g, ref_g)
    for gf, gr in zip(g_act, g_ref, strict=True):
        assert (gf.float() - gr.float()).norm() < 5e-3 * gr.float().norm()

    x_in = torch.randn((1, 256, 256), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wq_p = (torch.randn((256, 256), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_()
    wk_p = (torch.randn((128, 256), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_()
    wv_p = (torch.randn((128, 256), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_()
    wg_p = (torch.randn((16, 256), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_()
    wq_n = torch.randn(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    wk_n = torch.randn(128, device="cuda", dtype=torch.bfloat16, requires_grad=True)
    cos = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16)
    sin = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16)
    dq = torch.randn((256, 2, 128), device="cuda", dtype=torch.bfloat16) / 8192
    dk = torch.randn((256, 1, 128), device="cuda", dtype=torch.bfloat16) / 8192
    dv = torch.randn((256, 1, 128), device="cuda", dtype=torch.bfloat16) / 8192
    dg_p = torch.randn((1, 256, 16), device="cuda", dtype=torch.bfloat16) / 8192
    joined_ref = F.linear(x_in, torch.cat((wq_p, wk_p, wv_p)))
    gate_ref = F.linear(x_in, wg_p)
    q_s, k_s, v_s = joined_ref.split((256, 128, 128), dim=-1)
    qn = lfm3_rms_norm(q_s.view(1, 256, 2, 128), wq_n, 1e-6, fused_rows=True)
    kn = lfm3_rms_norm(k_s.view(1, 256, 1, 128), wk_n, 1e-6, fused_rows=True)
    qr_ref, kr_ref = apply_lfm3_rotary_bthd(qn, kn, cos, sin, upcast=True)
    vr_ref = v_s.contiguous().view(256, 1, 128)
    qkv_params = (x_in, wq_p, wk_p, wv_p, wg_p, wq_n, wk_n)
    qkv_grads_ref = torch.autograd.grad((qr_ref[0], kr_ref[0], vr_ref, gate_ref), qkv_params, (dq, dk, dv, dg_p))
    qf, kf, vf, gate_act = _FusedQKVProjNormRopeGate.apply(
        x_in, wq_p, wk_p, wv_p, wg_p, wq_n, wk_n, cos, sin, 2, 1, 1, 1e-6, 1e-6, True
    )
    qkv_grads_act = torch.autograd.grad((qf, kf, vf, gate_act), qkv_params, (dq, dk, dv, dg_p))
    for out_f, out_r in zip((qf, kf, vf, gate_act), (qr_ref[0], kr_ref[0], vr_ref, gate_ref), strict=True):
        assert (out_f.float() - out_r.float()).norm() < 1e-3 * out_r.float().norm()
    for gf, gr in zip(qkv_grads_act, qkv_grads_ref, strict=True):
        assert max_abs_rel_err(gf, gr) < 0.18

    xc_in = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16, requires_grad=True)
    w_in = (torch.randn((384, 128), device="cuda", dtype=torch.bfloat16) * 0.04).requires_grad_()
    w_cv = (torch.randn((128, 1, 7), device="cuda", dtype=torch.bfloat16) * 0.1).requires_grad_()
    docs = torch.zeros((1, 256), device="cuda", dtype=torch.int32)
    docs[:, 128:] = 1
    dy_cv = torch.randn((1, 256, 128), device="cuda", dtype=torch.bfloat16) / 8192
    cv_ref = _GatedFilter.apply(F.linear(xc_in, w_in), w_cv, docs)
    cv_grads_ref = torch.autograd.grad(cv_ref, (xc_in, w_in, w_cv), dy_cv)
    cv_act = _NVFP4InProjGatedFilter.apply(xc_in, w_in, w_cv, docs)
    cv_grads_act = torch.autograd.grad(cv_act, (xc_in, w_in, w_cv), dy_cv)
    assert torch.equal(cv_act, cv_ref)
    for gf, gr in zip(cv_grads_act, cv_grads_ref, strict=True):
        assert max_abs_rel_err(gf, gr) < 0.18


@gpu_test_main(exact_world_size=1, prefix="lfm3_precision", process_group=False, partial_state=False)
def run(ctx):
    modes = [
        m
        for m in MODES
        if m not in ("packed-int4", "nvfp4-backward", "nvfp4-mlp") or torch.cuda.get_device_capability() == (12, 0)
    ]
    for mode in modes:
        check_mode(mode)
    check_recomputed_gates()
    check_direct_weight_pack()
    check_fused_gate_up()
    ada_checks = {}
    if torch.cuda.get_device_capability() == (12, 0):
        check_packed_norm()
        check_packed_norm(fused_rows=True)
        if torch.__version__.startswith("2.11."):
            check_strided_heads_and_residual()
            check_sandwich_and_attention_fusions()
            ada_checks["sandwich_and_attention_fusions"] = True
        check_nvfp4_pack()
        check_joined_gate_up()
        ada_checks["joined_gate_up"] = True
        check_mlp_gradient_packing()
        check_rms_norm_output_writes()
        check_vocabulary_chunk_boundaries()
        ada_checks["nvfp4_packing"] = True
        ada_checks["packed_rms_norm"] = True
    if torch.cuda.get_device_capability() in {(8, 9), (12, 0)}:
        check_ada_vocabulary()
        ada_checks["ada_vocabulary"] = True
    return {
        "checks": {
            **dict.fromkeys(modes, True),
            **ada_checks,
            "recomputed_gates": True,
            "direct_weight_pack": True,
            "fused_gate_up": True,
        }
    }


if __name__ == "__main__":
    run()
