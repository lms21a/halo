#!/usr/bin/env python
"""Push a tiny Transformers LFM3 from GPU 0 through Halo's NCCL client to a fresh rollout server on GPU 1."""

import math
import os
import subprocess
import sys
from contextlib import ExitStack
from pathlib import Path

import torch

from halo.model_loading.model_preparation import apply_family_patches
from halo.trainers.grpo.rollout.weight_push import sync_weights_to_client
from halo.weight_sync.clients.lfm3 import LFM3WeightSyncClient
from tests.common.harness import gpu_test_main
from tests.common.ports import free_port
from tests.common.repo import REPO_ROOT
from tests.common.tiny_models import build_tiny_lfm3, word_level_tokenizer

_ROWS = (([8, 17, 23], [5, 11, 31, 9]), (list(range(5, 20)), [37, 19, 7]))


def _stop_server(process):
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _served_scores(client):
    return torch.tensor(
        [p for prompt, completion in _ROWS for p in client.score_completion_logprobs(prompt, completion)]
    )


@torch.no_grad()
def _trainer_scores(model):
    scores = []
    for prompt, completion in _ROWS:
        ids = torch.tensor(prompt + completion, device=model.device)
        logits = model(ids[None], use_cache=False).logits[0, len(prompt) - 1 : -1]
        scores.append(logits.float().log_softmax(-1).gather(1, ids[len(prompt) :, None]).flatten().cpu())
    return torch.cat(scores)


@gpu_test_main(prefix="lfm3_weight_sync", partial_state=False, process_group=False)
def run(ctx) -> dict:
    if torch.cuda.device_count() < 2:
        raise RuntimeError("LFM3 weight sync needs two visible GPUs, one for the trainer and one for the actor.")
    torch.cuda.set_device(ctx.device)
    checkpoint = Path(ctx.output_dir) / "lfm3"
    model = build_tiny_lfm3()
    apply_family_patches(model.config, "eager")
    model.save_pretrained(checkpoint)
    tokenizer = word_level_tokenizer([f"word{i}" for i in range(model.config.vocab_size - 2)])
    for token in ("bos", "eos", "pad"):
        setattr(
            tokenizer, f"{token}_token", tokenizer.convert_ids_to_tokens(getattr(model.config, f"{token}_token_id"))
        )
    tokenizer.save_pretrained(checkpoint)
    model.to(ctx.device)

    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    actor_device = visible.split(",")[1].strip() if visible else "1"
    port = free_port()
    import_path = os.pathsep.join(filter(None, (str(REPO_ROOT), os.environ.get("PYTHONPATH"))))
    with ExitStack() as cleanup:
        actor = subprocess.Popen(
            [
                sys.executable,
                "scripts/inference/lfm3_server.py",
                "--model",
                str(checkpoint),
                "--host",
                "127.0.0.1",
                "--port",
                str(port),
                "--max-batch-size",
                "2",
                "--max-model-len",
                str(model.config.max_position_embeddings),
                "--sliding-kv-cache",
            ],
            cwd=REPO_ROOT,
            env={**os.environ, "CUDA_VISIBLE_DEVICES": actor_device, "PYTHONPATH": import_path},
        )
        cleanup.callback(_stop_server, actor)
        client = LFM3WeightSyncClient(f"http://127.0.0.1:{port}", group_host="127.0.0.1", connection_timeout=240)
        cleanup.callback(client.close_http_session)

        def info():
            return client.request("GET", "/server_info", retry=False, timeout=10).json()

        initial = info()
        assert actor.poll() is None and initial["model_path"] == str(checkpoint) and initial["weight_version"] == 0
        cleanup.callback(client.close_communicator)
        client.init_communicator(device=ctx.device)

        def push(version):
            sync_weights_to_client(model, client, is_main=True, is_tp_main=True)
            after = info()
            assert after["instance_id"] == initial["instance_id"] and after["weight_version"] == version
            assert after["paused"] is False
            return _served_scores(client)

        baseline = _served_scores(client)
        torch.testing.assert_close(baseline, _trainer_scores(model), rtol=0, atol=0.12)
        uniform = torch.full_like(baseline, -math.log(model.config.vocab_size))
        assert (baseline - uniform).abs().max().item() > 0.02
        assert torch.equal(push(1), baseline)

        final_norm = model.model.embedding_norm.weight
        original = final_norm.detach().clone()
        with torch.no_grad():
            final_norm.zero_()
        torch.testing.assert_close(push(2), uniform, rtol=0, atol=1e-6)
        completion = client.request(
            "POST",
            "/v1/completions",
            retry=False,
            timeout=30,
            json={"prompt": _ROWS[0][0], "temperature": 0.0, "max_tokens": 2, "logprobs": 2},
        ).json()["choices"][0]["logprobs"]["token_logprobs"]
        torch.testing.assert_close(torch.tensor(completion), uniform[:2], rtol=0, atol=1e-6)

        with torch.no_grad():
            final_norm.copy_(original)
        assert torch.equal(push(3), baseline)
    return {"checks": {"unchanged_push": True, "uniform_after_update": True, "restored_policy": True}}


if __name__ == "__main__":
    run()
