#!/usr/bin/env python
"""Ragged hybrid state, causal completion scoring, validated policy publication and sampler laws."""

from dataclasses import replace

import pytest
import torch

from halo.inference.lfm3.cache import LFM3HybridCache
from halo.inference.lfm3.continuations import match_prefix_slots
from halo.inference.lfm3.engine import LFM3Engine, causal_prefill_conv
from halo.inference.lfm3.generation import processed_logprobs
from halo.inference.lfm3.tokens import flatten_token_batches
from halo.inference.lfm3.weights import LFM3Config, LFM3PackedWeights


def _config(tied=True):
    return LFM3Config(
        vocab_size=23,
        hidden_size=8,
        intermediate_size=12,
        num_hidden_layers=3,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=4,
        layer_types=("conv", "full_attention", "sliding_attention"),
        max_position_embeddings=32,
        sliding_window=3,
        tie_word_embeddings=tied,
        pad_token_id=0,
        eos_token_id=22,
    )


def _state(config):
    gen = torch.Generator().manual_seed(713)
    return {
        name: torch.randn(shape, generator=gen) * 0.2 + ("norm" in name)
        for name, shape in config.expected_state_shapes().items()
    }


@pytest.mark.parametrize("tied", [True, False])
def test_refresh_keeps_storage_and_validates_every_key_before_copy(tied):
    config = _config(tied)
    first = _state(config)
    actor = LFM3Engine(LFM3PackedWeights.from_state_dict(config, first, device="cpu", dtype=torch.float32))
    packed = actor.weights.layers[1].attention.qkv_weight
    pointer = packed.data_ptr()
    old = packed.clone()
    changed = {key: tensor + 1 for key, tensor in first.items()}
    if tied:
        changed["lm_head.weight"] = changed["model.embed_tokens.weight"].clone()
    invalid = dict(changed)
    invalid["model.layers.2.self_attn.o_proj.weight"] = torch.zeros(2)
    with pytest.raises(ValueError, match="self_attn.o_proj.weight"):
        actor.sync_from_state_dict(invalid)
    torch.testing.assert_close(packed, old)
    assert actor.weight_version == 0
    assert actor.sync_from_state_dict(changed) == 1
    assert pointer == packed.data_ptr()
    torch.testing.assert_close(packed, old + 1)
    assert (actor.weights.lm_head_weight.data_ptr() == actor.weights.embed_tokens.data_ptr()) == tied
    if tied:
        changed["lm_head.weight"] += 1
        with pytest.raises(ValueError, match="Tied"):
            actor.sync_from_state_dict(changed)
    torch.testing.assert_close(actor.weights.embed_tokens, first["model.embed_tokens.weight"] + 1)


def test_seven_tap_state_excludes_padding_and_new_prompts_replace_the_previous_tail():
    hidden, batch, tokens = 2, 2, 10
    b = torch.ones(batch, tokens, hidden)
    c = torch.arange(1, tokens + 1, dtype=torch.float32).reshape(1, -1, 1).expand_as(b)
    x = torch.arange(b.numel(), dtype=torch.float32).reshape_as(b)
    lengths = torch.tensor([3, 10])
    weights = torch.arange(1, 15, dtype=torch.float32).view(hidden, 7)
    state = torch.full((batch, hidden, 7), 1500.0)
    actual = causal_prefill_conv(torch.cat([b, c, x], dim=-1), weights, lengths, state)
    for row, length in enumerate(lengths.tolist()):
        padded = torch.cat([torch.zeros(6, hidden), x[row, :length]])
        for index in range(length):
            expected = c[row, index] * (padded[index : index + 7].T * weights).sum(dim=-1)
            torch.testing.assert_close(actual[row, index], expected)
        torch.testing.assert_close(state[row], padded[-7:].T)


def test_native_score_selects_every_completion_token_after_the_correct_prefix():
    config = _config()
    engine = LFM3Engine(LFM3PackedWeights.from_state_dict(config, _state(config), device="cpu", dtype=torch.float32))
    prompts, completions = [[1, 2], [8, 7, 6, 5, 4]], [[3, 4, 22], [11, 12]]
    actual = engine.score_completions(prompts, completions, max_prefill_tokens=20, head_chunk_size=2)
    for prompt, completion, row in zip(prompts, completions, actual, strict=True):
        expected = []
        for i, token in enumerate(completion):
            prefix = engine.prefill(*flatten_token_batches([prompt + completion[:i]]))
            expected.append(prefix.next_token_logits[0].float().log_softmax(0)[token].item())
        assert row == pytest.approx(expected, abs=2e-5)


def test_processed_logprobs_include_crossing_token_and_temperature():
    values = torch.tensor([[0.50, 0.35, 0.14, 0.01]]).log() * 2
    kwargs = {"temperature": 2, "top_k": 3, "top_p": 0.7, "min_p": 0.1, "seen": None, "repetition_penalty": 1}
    actual = processed_logprobs(values, **kwargs)
    torch.testing.assert_close(actual.exp(), torch.tensor([[0.5 / 0.85, 0.35 / 0.85, 0, 0]]))
    greedy = processed_logprobs(values, **(kwargs | {"temperature": 0}))
    torch.testing.assert_close(greedy, values.log_softmax(-1))


def test_ragged_ring_wraps_only_sliding_layers_and_forks_active_history():
    cfg = _config()
    engine = LFM3Engine(LFM3PackedWeights.from_state_dict(cfg, _state(cfg), device="cpu", dtype=torch.float32))
    cache = LFM3HybridCache.allocate(engine, max_slots=2, max_seq_len=12, compressed=False)
    assert [layer.size(1) for layer in cache.k_cache] == [12, 3]
    keys = torch.arange(2 * 8 * 4, dtype=torch.float32).view(2, 8, 1, 4)
    lengths = torch.tensor([2, 8])
    for layer in (0, 1):
        cache.store_prefill(layer, keys, keys + 1, prompt_lengths=lengths)
    expected = torch.stack((keys[1, 6], keys[1, 7], keys[1, 5]))
    torch.testing.assert_close(cache.k_cache[1][1], expected, rtol=0, atol=0)
    torch.testing.assert_close(cache.k_cache[1][0, :2], keys[0, :2], rtol=0, atol=0)
    assert cache.k_cache[1][0, 2].count_nonzero() == 0
    torch.testing.assert_close(cache.k_cache[0][1, :8], keys[1], rtol=0, atol=0)
    cache.seq_lens.copy_(lengths)
    cache.conv_state.fill_(17)
    fork = LFM3HybridCache.allocate(engine, max_slots=2, max_seq_len=16, compressed=False)
    fork.copy_prefix_from(cache, torch.tensor([1, 1]), 8)
    assert fork.seq_lens.tolist() == [8, 8]
    fork.conv_state[:, 0].zero_()
    assert (fork.conv_state[:, 1] == 17).all()
    torch.testing.assert_close(fork.v_cache[1][0], expected + 1, rtol=0, atol=0)


@pytest.mark.parametrize(
    ("kind", "legacy", "fraction", "scale"),
    [("default", True, 0.5, 1.0), ("default", False, 1.0, 1.0), ("proportional", False, 0.5, 2.0)],
)
def test_rope_honors_release_and_native_transformers_schemas(kind, legacy, fraction, scale):
    cfg = _config()
    data = {
        **vars(cfg),
        "model_type": "lfm3",
        "conv_L_cache": 7,
        "use_sandwich_norm": True,
        "rope_parameters": {
            "full_attention": {"rope_type": kind, "rope_theta": 1000, "partial_rotary_factor": 0.5, "factor": 2.0},
            "sliding_attention": {"rope_type": "default", "rope_theta": 100},
        },
        "layer_types": list(cfg.layer_types),
    }
    if legacy:
        data["auto_map"] = {"AutoModelForCausalLM": "modeling_lfm3.Lfm3ForCausalLM"}
    parsed = LFM3Config.from_hub_config(data)
    actor = LFM3Engine(LFM3PackedWeights.from_state_dict(parsed, _state(parsed), device="cpu", dtype=torch.float32))
    for layer, theta, f, k in (("full_attention", 1000, fraction, scale), ("sliding_attention", 100, 1.0, 1.0)):
        inv = torch.tensor(
            [
                (1 / theta ** (2 * i / parsed.head_dim)) / k if i < int(f * parsed.head_dim) // 2 else 0
                for i in range(parsed.head_dim // 2)
            ]
        )
        cos, sin = actor._rope_by_type[layer]
        torch.testing.assert_close(cos[13], (13 * inv).cos())
        torch.testing.assert_close(sin[13], (13 * inv).sin())


def test_parked_slots_require_a_proper_exact_prefix_and_can_only_be_claimed_once():
    prefixes = {0: (1, 2), 1: (1, 2, 3), 2: (5,)}
    assert match_prefix_slots([[1, 2, 3, 9], [1, 2, 3, 8], [5], [7, 2, 8]], prefixes) == {0: 1, 1: 0}
    # Equal histories belong to independent samples. The last parked slot wins a tie.
    assert match_prefix_slots([[1, 2, 4]], {0: (1, 2), 1: (1, 2)}) == {0: 1}


def test_failed_device_copy_blocks_inference_until_a_complete_retry(monkeypatch):
    config = _config()
    state = _state(config)
    actor = LFM3Engine(LFM3PackedWeights.from_state_dict(config, state, device="cpu", dtype=torch.float32))

    def fail_after_one_copy(weights, _state):
        weights.embed_tokens.fill_(400)
        raise RuntimeError("simulated copy failure")

    with monkeypatch.context() as patch:
        patch.setattr(LFM3PackedWeights, "copy_from_state_dict_", fail_after_one_copy)
        with pytest.raises(RuntimeError, match="simulated copy failure"):
            actor.sync_from_state_dict(state)
    with pytest.raises(RuntimeError, match="republish"):
        actor.score_completions([[1]], [[2]])
    assert actor.sync_from_state_dict(state) == 1
    assert len(actor.score_completions([[1]], [[2]])[0]) == 1


def test_invalid_layer_shapes_are_refused():
    with pytest.raises(ValueError, match="Invalid LFM3 layer types"):
        replace(_config(), layer_types=("conv", "sliding_attention", "unexpected")).validate()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
