"""Exercise the ordinary family patch hook, the checkpoint layout and the native packed decoder."""

import hashlib
import inspect
from types import ModuleType

import pytest
import torch
import torch.nn.functional as F
from transformers.models.lfm3 import Lfm3Config
from transformers.models.lfm3.modeling_lfm3 import Lfm3MLP, Lfm3RMSNorm, Lfm3RotaryEmbedding

from halo.model_loading.model_preparation import apply_family_patches
from halo.models.families import lfm3
from halo.models.families.lfm3 import apply_lfm3_rotary_config
from halo.models.segment_markers import segment_marker_kwargs, segment_markers_for
from tests.common.tiny_models import build_tiny_lfm3


def test_packed_logits_and_checkpoint_layout(tmp_path):
    model = build_tiny_lfm3().float().train()
    keys = tuple(model.state_dict())
    apply_family_patches(model.config, "eager")
    apply_family_patches(model.config, "eager")
    ids = torch.tensor([[11, 12, 15, 19, 23, 25, 29, 31]])
    position = torch.tensor([[0, 1, 2, 0, 0, 1, 2, 3]])
    markers = segment_marker_kwargs(position, segment_markers_for(model.config))
    assert "seq_idx" in markers
    packed = model(ids, position_ids=position, use_cache=False, **markers).logits
    separate = torch.cat([model(doc, use_cache=False).logits for doc in ids.split((3, 1, 4), dim=1)], dim=1)
    torch.testing.assert_close(packed, separate, atol=2e-5, rtol=1e-5)
    packed.sum().backward()
    assert model.model.layers[0].conv.conv.weight.grad.abs().amax() > 0
    assert model.model.layers[0].feed_forward.w2.weight.grad.abs().amax() > 0
    assert tuple(model.state_dict()) == keys
    model.save_pretrained(tmp_path)
    reloaded = type(model).from_pretrained(tmp_path, attn_implementation="eager").eval()
    assert reloaded.lm_head.weight.data_ptr() == reloaded.model.embed_tokens.weight.data_ptr()
    with torch.no_grad():
        torch.testing.assert_close(reloaded(ids, use_cache=False).logits, model(ids, use_cache=False).logits)


def test_native_width_seven_cache_and_packed_refusals():
    model = build_tiny_lfm3().float().eval()
    apply_family_patches(model.config, "eager")
    ids = torch.tensor([[11, 12, 15, 19]])
    with torch.no_grad():
        prefix = model(ids[:, :3], use_cache=True)
        token = model(ids[:, 3:], cache=prefix.cache, use_cache=True)
        full = model(ids, use_cache=False)
        torch.testing.assert_close(token.logits[:, -1], full.logits[:, -1], atol=2e-5, rtol=1e-5)
    positions = torch.tensor([[0, 1, 0, 1]])
    with pytest.raises(ValueError, match="use_cache=False"):
        model(ids, position_ids=positions, use_cache=True)
    with pytest.raises(ValueError, match="different packed"):
        model(ids, position_ids=positions, seq_idx=torch.zeros_like(positions), use_cache=False)
    with pytest.raises(ValueError, match="without padding"):
        model(ids, position_ids=positions, attention_mask=torch.tensor([[1, 1, 1, 0]]), use_cache=False)


def test_hooked_down_projection_keeps_its_output():
    config = build_tiny_lfm3().config
    apply_family_patches(config, "eager")
    mlp = Lfm3MLP(config).train()
    inputs = torch.linspace(-1, 1, config.hidden_size).reshape(1, 1, -1)
    without = mlp(inputs)
    with mlp.w2.register_forward_hook(lambda _, _args, y: y + 5):
        torch.testing.assert_close(mlp(inputs), without + 5)


@pytest.mark.parametrize("weight_dtype", [torch.bfloat16, torch.float32])
def test_rmsnorm_saves_narrow_input_and_preserves_autocast_gradients(weight_dtype):
    config = build_tiny_lfm3().config
    apply_family_patches(config, "eager")
    norm = Lfm3RMSNorm(128).to(dtype=weight_dtype).train()
    with torch.no_grad():
        norm.weight.copy_(torch.linspace(0.5, 1.5, 128))
    x = torch.linspace(-3, 2, 128 * 24).reshape(3, 8, 128).transpose(0, 1).bfloat16().requires_grad_()
    probe = torch.cos(x.detach().float()).to(weight_dtype)

    def evaluate(call):
        saved = []

        def record(tensor):
            saved.append((tensor.dtype, tensor.numel(), tensor.data_ptr()))
            return tensor

        with (
            torch.autocast("cpu", dtype=torch.bfloat16),
            torch.autograd.graph.saved_tensors_hooks(record, lambda t: t),
        ):
            output = call(x)
        return (output, *torch.autograd.grad(output, (x, norm.weight), probe)), saved

    original = inspect.unwrap(type(norm).forward)
    expected, stock_saved = evaluate(lambda states: original(norm, states))
    observed, saved = evaluate(norm)
    for actual, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert any(dtype == torch.float32 and size == x.numel() for dtype, size, _ in stock_saved)
    assert [(dtype, size, ptr) for dtype, size, ptr in saved if size] == [(x.dtype, x.numel(), x.data_ptr())]


def test_verified_remote_conv_rebuilds_its_window(tmp_path, monkeypatch):
    class RemoteMLP(Lfm3MLP):
        forward = inspect.unwrap(Lfm3MLP.forward)

    class RemoteRMSNorm(Lfm3RMSNorm):
        forward = inspect.unwrap(Lfm3RMSNorm.forward)

    class RemoteConv(torch.nn.Module):
        conv_kernel_size = 7

        def __init__(self):
            super().__init__()
            self.weight = torch.nn.Parameter(torch.linspace(-1, 1, 21).view(3, 7))

        def _segmented_conv(self, hidden_states, seq_idx):
            windows = F.pad(hidden_states, (6, 0)).unfold(-1, 7, 1)
            ids = F.pad(seq_idx, (6, 0), value=-1).unfold(-1, 7, 1)
            return torch.einsum("bctk,ck->bct", windows * (ids == ids[..., -1:]).unsqueeze(1), self.weight)

    remote = ModuleType("lfm3_test_modeling")
    remote.Lfm3MLP, remote.Lfm3RMSNorm, remote.Lfm3ShortConv = RemoteMLP, RemoteRMSNorm, RemoteConv
    RemoteMLP.__module__ = remote.__name__
    path = tmp_path / "modeling.py"
    path.write_bytes(b"test model source")
    remote.__file__ = str(path)
    # An unrecognized file keeps both original methods. Admit this fixture to exercise the same loader hook offline.
    original = RemoteConv._segmented_conv
    lfm3.patch_remote_lfm3_learner(remote)
    assert RemoteConv._segmented_conv is original
    conv = RemoteConv()
    x = torch.arange(48, dtype=torch.float32).reshape(1, 3, 16).requires_grad_()
    ids = torch.arange(16).div(4, rounding_mode="floor").unsqueeze(0)

    def run():
        saved_sizes = []

        def record(tensor):
            saved_sizes.append(tensor.numel())
            return tensor

        with torch.autograd.graph.saved_tensors_hooks(record, lambda t: t):
            y = conv._segmented_conv(x, ids)
        return (y, *torch.autograd.grad(y.square().sum(), (x, conv.weight))), saved_sizes

    expected, stock_sizes = run()
    monkeypatch.setattr(lfm3, "_LIQUID_MODELING_SHA256", hashlib.sha256(path.read_bytes()).hexdigest())
    lfm3.patch_remote_lfm3_learner(remote)
    observed, saved = run()
    for actual, reference in zip(observed, expected, strict=True):
        torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert max(stock_sizes) == x.numel() * 7 and max(saved) <= x.numel()


def test_original_liquid_rotary_frequencies():
    rope = {
        "full_attention": {"rope_type": "default", "rope_theta": 1_000_000.0, "partial_rotary_factor": 0.5},
        "sliding_attention": {"rope_type": "default", "rope_theta": 10_000.0},
    }
    config = Lfm3Config(rope_parameters=rope, architectures=["Lfm3ForCausalLM"])
    config.auto_map = {"AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"}
    apply_lfm3_rotary_config(config)
    rotary = Lfm3RotaryEmbedding(config)
    expected_full = torch.cat((1 / (1_000_000.0 ** (torch.arange(0, 64, 2).float() / 128)), torch.zeros(32)))
    expected_sliding = 1 / (10_000.0 ** (torch.arange(0, 128, 2).float() / 128))
    torch.testing.assert_close(rotary.full_attention_inv_freq, expected_full, rtol=0, atol=0)
    torch.testing.assert_close(rotary.sliding_attention_inv_freq, expected_sliding, rtol=0, atol=0)
    assert config.rope_parameters["full_attention"]["rope_type"] == "proportional"
    custom = Lfm3Config(rope_parameters=rope)
    apply_lfm3_rotary_config(custom)
    assert custom.rope_parameters["full_attention"]["rope_type"] == "default"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
