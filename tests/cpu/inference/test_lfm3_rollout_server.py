"""Native actor HTTP wire format and policy boundaries while requests are queued."""

import asyncio
import json
from collections import namedtuple
from threading import Event
from types import SimpleNamespace

import pytest
from aiohttp.test_utils import TestClient, TestServer

from halo.entrypoints.lfm3_server import LFM3Server
from halo.environments.rollout_config import LFM3_BACKEND
from halo.environments.rollouts.engine_wire import capture_generation_tokens
from halo.inference.lfm3_batcher import LFM3Batcher
from halo.inference.lfm3_protocol import SamplingOptions, parse_lfm3_message

Row = namedtuple("Row", "token_ids logprobs finish_reason top_logprobs")


class Actor:
    config = SimpleNamespace(vocab_size=32, eos_token_id=2)
    weights = SimpleNamespace(fp8_resident=False)
    max_model_len = 64
    weight_version = 0
    serving_prefix_hits = 0

    def expected_state_shapes(self):
        return {"x": (1,)}

    def generate_batch(self, prompts, **kwargs):
        assert kwargs["ignore_eos"]
        return [Row([7, 2], [-1.25, -0.5], "stop", None) for _ in prompts]

    def score_completions(self, prompts, completions):
        return [[-float(t) for t in row] for row in completions]

    def clear_prefix_cache(self):
        self.cache_flushed = True


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        assert messages[1]["tool_calls"][0]["function"]["arguments"] == {"number": 7}
        return "prompt<think>"

    def encode(self, text, **kwargs):
        return [1, 3, 4]

    def decode(self, ids, **kwargs):
        assert ids == [7]
        return "private reasoning</think>42"


def test_chat_and_prefill_scores_follow_halo_wire():
    async def exchange():
        server = LFM3Server(Actor(), Tokenizer(), "test", None, max_batch_size=2, seed=6)
        async with TestClient(TestServer(server.application())) as client:
            info = await (await client.get("/server_info")).json()
            assert info["native_precision"] == "bf16" and info["prefix_cache_hits"] == 0
            request = {
                "model": "test",
                "messages": [
                    {"role": "user", "content": "Count"},
                    {"role": "assistant", "tool_calls": [{"function": {"name": "read", "arguments": '{"number":7}'}}]},
                ],
                "return_meta_info": True,
                "return_prompt_token_ids": True,
                "logprobs": True,
                "max_tokens": 2,
            }
            response = await client.post("/v1/chat/completions", json=request)
            assert response.status == 200
            data = await response.json()
            choice = data["choices"][0]
            assert capture_generation_tokens(choice, data, LFM3_BACKEND) == ([7, 2], [-1.25, -0.5], [1, 3, 4])
            assert choice["message"]["content"] == "42"
            assert choice["message"]["reasoning_content"] == "private reasoning"
            response = await client.post(
                "/generate",
                json={"input_ids": [1, 3, 7, 8], "sampling_params": {"max_new_tokens": 0}, "logprob_start_len": 1},
            )
            assert (await response.json())["meta_info"]["input_token_logprobs"] == [
                [None, 3, None],
                [-7.0, 7, None],
                [-8.0, 8, None],
            ]
            for patch in ({"model": "other"}, {"max_tokens": 64}, {"stop_token_ids": [-1]}):
                assert (await client.post("/v1/chat/completions", json={**request, **patch})).status == 400
            assert (await client.post("/pause_generation", json={"mode": "drain"})).status == 200
            assert (await client.post("/flush_cache")).status == 200 and server.engine.cache_flushed
            assert (await client.post("/continue_generation")).status == 200

    asyncio.run(exchange())


def test_cancelled_device_operation_still_blocks_policy_publication():
    async def exercise():
        started, release = Event(), Event()
        batcher = LFM3Batcher(Actor(), max_batch_size=1)

        def receive():
            started.set()
            assert release.wait(5)

        try:
            transfer = asyncio.create_task(batcher.run_on_device(receive))
            assert await asyncio.to_thread(started.wait, 5)
            transfer.cancel()
            pause = asyncio.create_task(batcher.pause())
            await asyncio.sleep(0)
            assert batcher.paused and not pause.done()
            release.set()
            await pause
            with pytest.raises(asyncio.CancelledError):
                await transfer
        finally:
            release.set()
            await batcher.close()

    asyncio.run(exercise())


def test_only_complete_tool_calls_outside_reasoning_are_dispatched():
    tools = [{"function": {"name": "lookup", "parameters": {"properties": {"code": {"type": "string"}}}}}]
    call = "<tool_call>\n<function=lookup>\n<parameter=code>\n007\n</parameter>\n</function>\n</tool_call>"
    message = parse_lfm3_message(call + "</think>answer" + call, thinking=True, tools=tools)
    assert message["reasoning_content"] == call
    assert message["content"] == "answer"
    calls = message["tool_calls"]
    assert len(calls) == 1 and json.loads(calls[0]["function"]["arguments"]) == {"code": "007"}
    malformed = call.replace("</parameter>", "")
    assert parse_lfm3_message(malformed, thinking=False, tools=tools)["content"] == malformed


def test_pause_drains_active_batch_and_queues_new_requests_until_resumed():
    class BlockingActor(Actor):
        def __init__(self):
            self.started, self.release = Event(), Event()
            self.seen = []

        def generate_batch(self, prompts, **kwargs):
            self.seen.append((prompts, self.weight_version))
            self.started.set()
            if not self.release.wait(5):
                raise RuntimeError("test generation timed out")
            return super().generate_batch(prompts, **kwargs)

    async def exercise():
        actor = BlockingActor()
        batcher = LFM3Batcher(actor, max_batch_size=2)
        options = SamplingOptions.from_request({"max_tokens": 2}, chat=True, eos_token_id=2, vocab_size=32)
        batcher.start()
        try:
            active = asyncio.create_task(batcher.generate([1], options, 0))
            assert await asyncio.to_thread(actor.started.wait, 5)
            draining = asyncio.create_task(batcher.pause())
            queued = asyncio.create_task(batcher.generate([3], options, 1))
            await asyncio.sleep(0)
            assert batcher.paused and not draining.done()
            actor.release.set()
            await asyncio.wait_for(draining, 5)
            await active
            assert actor.seen == [([[1]], 0)] and not queued.done()
            actor.weight_version = 1
            await batcher.resume()
            await asyncio.wait_for(queued, 5)
            assert actor.seen == [([[1]], 0), ([[3]], 1)]
        finally:
            actor.release.set()
            await batcher.close()

    asyncio.run(exercise())


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
