#!/usr/bin/env python
"""Compare native cached decode with independently scored Transformers LFM3 sequences and reload live weights."""

import torch

from halo.inference.lfm3.compressed_kv import store_kv
from halo.inference.lfm3.engine import LFM3Engine
from halo.inference.lfm3.tokens import SamplingConfig
from halo.inference.lfm3.weights import LFM3Config, LFM3PackedWeights
from halo.model_loading.model_preparation import apply_family_patches
from tests.common.harness import gpu_test_main, record_check
from tests.common.tiny_models import build_tiny_lfm3


def _fixture():
    reference = build_tiny_lfm3().to("cuda")
    apply_family_patches(reference.config, "eager")
    geometry = LFM3Config.from_hub_config(reference.config.to_dict())
    native = LFM3Engine(
        LFM3PackedWeights.from_state_dict(geometry, reference.state_dict(), device="cuda", dtype=torch.bfloat16),
        max_model_len=64,
    )
    return reference, native


@torch.inference_mode()
def _compare_and_publish():
    reference, actor = _fixture()
    actor.enable_cuda_graphs(sliding_kv_cache=True)
    actor.prepare_serving(max_batch_size=3)
    prompts = [[7, 13, 15, 8], list(range(1, 13))]
    output = actor.generate_batch(
        prompts, max_new_tokens=12, temperature=0.8, top_logprobs=2, seed=[4, 5], ignore_eos=True
    )
    for prompt, row in zip(prompts, output, strict=True):
        tokens = torch.tensor(prompt + row.token_ids, device="cuda")
        scores = reference(tokens[None], use_cache=False).logits[0, len(prompt) - 1 : -1].float()
        logprobs = (scores / 0.8).log_softmax(-1).gather(1, tokens[len(prompt) :, None]).flatten()
        torch.testing.assert_close(torch.tensor(row.logprobs, device="cuda"), logprobs, rtol=0.01, atol=0.12)
        assert len(row.top_logprobs) == 12 and all(len(head) == 2 for head in row.top_logprobs)
    decoder = actor._cuda_decoder
    graph = next(iter(decoder.graphs.values())).graph
    with torch.no_grad():
        reference.model.embed_tokens.weight.zero_()
    version = actor.sync_from_state_dict(reference.state_dict())
    row = actor.generate_batch([[7, 13]], max_new_tokens=3, temperature=0, top_logprobs=2, ignore_eos=True)[0]
    assert version == 1 and row.token_ids == [0, 0, 0]
    expected = -torch.tensor(256.0).log()
    torch.testing.assert_close(torch.tensor(row.logprobs), expected.expand(3), rtol=1e-5, atol=1e-5)
    assert next(iter(decoder.graphs.values())).graph is graph


@torch.inference_mode()
def _ring_and_tool_resume():
    reference, actor = _fixture()
    options = {
        "fp8_mlp": True,
        "fp8_operators": True,
        "fp8_lm_head": True,
        "fp8_prefill": True,
        "fp8_resident": True,
        "fp8_kv": True,
        "sliding_kv_cache": True,
    }
    actor.enable_cuda_graphs(**options)
    assert actor.weights.fp8_resident
    prompt = list(range(1, 15))
    cfg = SamplingConfig(max_new_tokens=3, temperature=1, ignore_eos=True, seed=44)

    def resume(mode):
        with actor.generation_session(max_batch_size=1, max_new_tokens=3, cache_len=48) as session:
            session.admit([prompt], [cfg])
            (first,) = session.poll(steps=3)
            extended = [*first.handle.prefix_token_ids, 19, 20, 21, 22, 23, 24, 25, 26, 27]
            session.resume([first.handle], [extended], [cfg], mode=mode, chunk_size=4)
            (last,) = session.poll(steps=3)
            return last.token_ids, torch.tensor(last.logprobs)

    serial_ids, serial_lp = resume("serial")
    chunk_ids, chunk_lp = resume("chunked")
    assert serial_ids == chunk_ids
    torch.testing.assert_close(serial_lp, chunk_lp, rtol=0.02, atol=0.12)
    packed = actor.weights.layers[0].w13_weight
    addresses = packed.values.data_ptr(), packed.scales.data_ptr()
    actor.sync_from_state_dict(reference.state_dict())
    assert addresses == (packed.values.data_ptr(), packed.scales.data_ptr())
    actor.prepare_serving(max_batch_size=2)
    rows = actor.generate_batch([prompt], max_new_tokens=3, seed=[44], ignore_eos=True, top_logprobs=2)
    assert len(rows) == 1 and len(rows[0].token_ids) == 3
    scores = actor.score_completions([prompt], [[1, 4]], head_chunk_size=1)
    assert len(scores[0]) == 2 and torch.isfinite(torch.tensor(scores[0])).all()


@torch.inference_mode()
def _parked_serving_requests():
    _, actor = _fixture()
    actor.enable_cuda_graphs(sliding_kv_cache=True)
    actor.prepare_serving(max_batch_size=2, reuse_prefixes=True)
    options = {"max_new_tokens": 3, "temperature": 1.0, "seed": [19], "ignore_eos": True}
    prompt = [4, 5, 6, 7, 8, 9]
    first = actor.generate_batch([prompt], **options)[0]
    extended = [*prompt, *first.token_ids, 25, 26, 27]
    # A probability probe uses the ordinary graph and leaves the lease intact.
    actor.generate_batch([[2]], max_new_tokens=1, top_logprobs=2)
    second = actor.generate_batch([extended], **options)[0]
    assert actor.serving_prefix_hits == 1
    expected = actor.score_completions([extended], [second.token_ids])[0]
    torch.testing.assert_close(torch.tensor(second.logprobs), torch.tensor(expected), rtol=0.01, atol=0.12)
    # Publish the same weights; no old lease can be reused on the new version.
    reference, _ = _fixture()
    actor.sync_from_state_dict(reference.state_dict())
    actor.generate_batch([[*extended, *second.token_ids, 28]], **options)
    assert actor.serving_prefix_hits == 1
    assert actor.clear_prefix_cache() == 1
    assert actor.clear_prefix_cache() == 0


@torch.inference_mode()
def _compressed_repeated_prompt_writes_private_tails():
    # Two samples share four prompt positions in one global layer. Each writes
    # its first suffix token at a different physical address.
    keys = torch.stack([torch.full((1, 2, 32), value, device="cuda", dtype=torch.bfloat16) for value in (2, 5)])
    kc = torch.zeros((1, 15, 2, 32), device="cuda", dtype=torch.float8_e4m3fn)
    vc = torch.zeros_like(kc)
    ks = torch.zeros((1, 15, 2), device="cuda")
    vs = torch.zeros_like(ks)
    store_kv(
        keys,
        keys,
        kc,
        vc,
        ks,
        vs,
        positions=torch.tensor([4, 4], device="cuda"),
        shared_prompt=(torch.tensor([4], device="cuda"), 2, 5),
    )
    materialized = kc.float() * ks[..., None]
    for column, expected in [(5, 2), (10, 5)]:
        torch.testing.assert_close(materialized[0, column], torch.full_like(materialized[0, column], expected))
    assert ks[0, :5].count_nonzero() == 0


@gpu_test_main(exact_world_size=1, prefix="lfm3_native_actor", partial_state=False)
def run(ctx) -> dict:
    checks = {}
    record_check(checks, "bf16_decode_served_logprobs_and_graph_reuse", _compare_and_publish)
    record_check(checks, "fp8_resident_ring_and_chunked_resume", _ring_and_tool_resume)
    record_check(checks, "parked_prefix_probe_and_refresh", _parked_serving_requests)
    record_check(checks, "shared_global_prefix_private_tail_writes", _compressed_repeated_prompt_writes_private_tails)
    return {"checks": checks}


if __name__ == "__main__":
    run()
