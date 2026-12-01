"""Serve the native LFM3 actor to Halo's async GRPO trainer."""

import argparse
import asyncio
import math
import random
import time
from uuid import uuid4

from aiohttp import web
from transformers import AutoTokenizer

from halo.data.conversation import parse_tool_call_arguments
from halo.entrypoints.lfm3_arguments import add_lfm3_precision_arguments, resolve_lfm3_graph_options
from halo.inference.lfm3.engine import LFM3Engine
from halo.inference.lfm3_batcher import LFM3Batcher
from halo.inference.lfm3_protocol import LFM3_PROTOCOL, SamplingOptions, parse_lfm3_message
from halo.weight_sync.lfm3_receiver import LFM3WeightReceiver


def _token_ids(ids, vocab_size):
    if not isinstance(ids, list) or not ids or any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
        raise ValueError("Expected a nonempty list of vocabulary IDs")
    return ids


@web.middleware
async def _request_errors(request, handler):
    try:
        return await handler(request)
    except (ValueError, KeyError, TypeError) as error:
        return web.json_response({"error": {"message": str(error)}}, status=400)


class LFM3Server:
    def __init__(self, engine, tokenizer, model, revision, *, max_batch_size, seed, graph_options=None):
        self.engine = engine
        self.tokenizer = tokenizer
        self.model = model
        self.graph_options = dict(graph_options or {})
        self.revision = revision
        self.batcher = LFM3Batcher(engine, max_batch_size)
        self.receiver = LFM3WeightReceiver(engine)
        self.control = asyncio.Lock()
        self.rng = random.Random(seed)
        self.instance_id = uuid4().hex

    def application(self):
        app = web.Application(middlewares=[_request_errors])
        app.router.add_get("/v1/models", self.models)
        app.router.add_get("/health", self.health)
        app.router.add_get("/server_info", self.server_info)
        app.router.add_post("/v1/chat/completions", self.generate)
        app.router.add_post("/v1/completions", self.generate)
        app.router.add_post("/generate", self.rescore)
        app.router.add_post("/detokenize", self.detokenize)
        for name in (
            "pause_generation",
            "continue_generation",
            "init_weights_update_group",
            "destroy_weights_update_group",
            "begin_weight_update",
            "end_weight_update",
            "update_weights_from_distributed",
            "flush_cache",
        ):
            app.router.add_post("/" + name, self.update)
        app.cleanup_ctx.append(self._lifetime)
        return app

    async def _lifetime(self, app):
        self.batcher.start()
        try:
            yield
        finally:
            await self.batcher.close()

    async def models(self, request):
        return web.json_response(
            {
                "object": "list",
                "data": [
                    {
                        "object": "model",
                        "id": self.model,
                        "owned_by": "local",
                        "max_model_len": self.engine.max_model_len,
                    }
                ],
            }
        )

    async def health(self, request):
        return web.json_response({"healthy": self.receiver.healthy}, status=200 if self.receiver.healthy else 503)

    async def server_info(self, request):
        return web.json_response(
            {
                "protocol": LFM3_PROTOCOL,
                "instance_id": self.instance_id,
                "model_type": "lfm3",
                "dtype": "bfloat16",
                "quantization": "fp8" if self.graph_options.get("fp8_mlp") else "",
                "weight_update_format": "hf_floating_point",
                "graph_options": self.graph_options,
                "native_precision": "fp8" if self.graph_options.get("fp8_mlp") else "bf16",
                "prefix_cache_hits": self.engine.serving_prefix_hits,
                "served_model_name": self.model,
                "model_path": self.model,
                "revision": self.revision,
                "reasoning_parser": "lfm3",
                "tool_call_parser": "lfm3",
                "tp_size": 1,
                "dp_size": 1,
                "paused": self.batcher.paused,
                "weight_version": self.engine.weight_version,
            }
        )

    async def detokenize(self, request):
        body = await request.json()
        ids = _token_ids(body["tokens"], self.engine.config.vocab_size)
        return web.json_response({"prompt": self.tokenizer.decode(ids, skip_special_tokens=False)})

    async def generate(self, request):
        body = await request.json()
        if body.get("model", self.model) != self.model:
            raise ValueError(f"This actor serves {self.model!r}")
        chat = request.path == "/v1/chat/completions"
        eos = self.engine.config.eos_token_id
        options = SamplingOptions.from_request(
            body, chat=chat, eos_token_id=eos, vocab_size=self.engine.config.vocab_size
        )
        if chat:
            messages = parse_tool_call_arguments(body["messages"])
            kwargs = dict(body.get("chat_template_kwargs") or {})
            if body.get("reasoning_effort") is not None:
                kwargs["reasoning_effort"] = body["reasoning_effort"]
            rendered = self.tokenizer.apply_chat_template(
                messages, tools=body.get("tools"), tokenize=False, add_generation_prompt=True, **kwargs
            )
            ids = self.tokenizer.encode(rendered, add_special_tokens=False)
            thinking = rendered.rstrip().endswith("<think>")
        else:
            prompt = body["prompt"]
            ids = self.tokenizer.encode(prompt) if isinstance(prompt, str) else prompt
            thinking = False
        _token_ids(ids, self.engine.config.vocab_size)
        if len(ids) + options.max_new_tokens > self.engine.max_model_len:
            raise ValueError("Prompt and completion budget exceed the actor's context window")
        seed = body.get("seed")
        if seed is None:
            seed = self.rng.getrandbits(63)
        if type(seed) is not int or not 0 <= seed < 2**63:
            raise ValueError("seed must be an integer between 0 and 2**63 - 1")
        row = await self.batcher.generate(ids, options, seed)
        visible_ids = row.token_ids[:-1] if row.token_ids and row.token_ids[-1] == eos else row.token_ids
        text = self.tokenizer.decode(visible_ids, skip_special_tokens=False)
        choice = {"index": 0, "finish_reason": row.finish_reason}
        if chat:
            message = parse_lfm3_message(text, thinking=thinking, tools=body.get("tools") or [])
            choice["message"] = message
            if message.get("tool_calls") and row.finish_reason == "stop":
                choice["finish_reason"] = "tool_calls"
            if body.get("return_prompt_token_ids"):
                choice["prompt_token_ids"] = ids
            if body.get("return_meta_info"):
                choice["meta_info"] = {
                    "output_token_logprobs": [[p, t, None] for t, p in zip(row.token_ids, row.logprobs, strict=True)]
                }
            if body.get("logprobs"):
                choice["logprobs"] = {
                    "content": [
                        {
                            "token": f"token_id:{t}",
                            "logprob": p,
                            "top_logprobs": [
                                {"token": f"token_id:{i}", "logprob": v} for i, v in candidates if math.isfinite(v)
                            ],
                        }
                        for t, p, candidates in zip(
                            row.token_ids, row.logprobs, row.top_logprobs or [[] for _ in row.token_ids], strict=True
                        )
                    ]
                }
        else:
            choice["text"] = text
            if options.top_logprobs:
                choice["logprobs"] = {
                    "tokens": [f"token_id:{t}" for t in row.token_ids],
                    "token_logprobs": row.logprobs,
                    "top_logprobs": [
                        {f"token_id:{i}": v for i, v in candidates if math.isfinite(v)}
                        for candidates in row.top_logprobs
                    ],
                }
        return web.json_response(
            {
                "id": f"cmpl-{uuid4().hex}",
                "model": self.model,
                "created": int(time.time()),
                "object": "chat.completion" if chat else "text_completion",
                "choices": [choice],
                "usage": {
                    "prompt_tokens": len(ids),
                    "completion_tokens": len(row.token_ids),
                    "total_tokens": len(ids) + len(row.token_ids),
                },
            }
        )

    async def rescore(self, request):
        body = await request.json()
        ids = _token_ids(body["input_ids"], self.engine.config.vocab_size)
        anchor = body["logprob_start_len"]
        if (
            body.get("sampling_params", {}).get("max_new_tokens") != 0
            or type(anchor) is not int
            or not 0 <= anchor < len(ids)
            or len(ids) > self.engine.max_model_len
        ):
            raise ValueError(
                "A rescore requires a prompt anchor, a zero generation budget and a complete in-window row"
            )
        completion = ids[anchor + 1 :]
        scores = await self.batcher.score(ids[: anchor + 1], completion) if completion else []
        entries = [[None, ids[anchor], None], *[[p, t, None] for t, p in zip(completion, scores, strict=True)]]
        return web.json_response({"meta_info": {"input_token_logprobs": entries}})

    async def update(self, request):
        body = await request.json() if request.can_read_body else {}
        route = request.path
        async with self.control:
            if route == "/pause_generation":
                if body.get("mode") != "drain":
                    raise ValueError("The native actor pauses by draining the current batch")
                await self.batcher.pause()
            elif route == "/continue_generation":
                if not self.receiver.healthy:
                    raise web.HTTPConflict(
                        text="A weight publication failed; publish a complete policy before resuming"
                    )
                await self.batcher.run_on_device(self.receiver.discard)
                await self.batcher.resume()
            elif route == "/init_weights_update_group":
                await self.batcher.run_on_device(self.receiver.join, **body)
            elif route == "/destroy_weights_update_group":
                await self.batcher.run_on_device(self.receiver.destroy, body["group_name"])
            elif not self.batcher.paused:
                raise web.HTTPConflict(text="Pause generation before changing weights")
            elif route == "/begin_weight_update":
                await self.batcher.run_on_device(self.receiver.begin)
            elif route == "/update_weights_from_distributed":
                await self.batcher.run_on_device(self.receiver.receive, **body)
            elif route == "/end_weight_update":
                await self.batcher.run_on_device(self.receiver.publish)
            elif route == "/flush_cache":
                await self.batcher.run_on_device(self.engine.clear_prefix_cache)
        return web.json_response({"success": True})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="LiquidAI/LFM3-1.7B")
    parser.add_argument("--revision")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--reuse-prefixes", action="store_true", help="Keep exact prior turns in a second decode graph"
    )
    add_lfm3_precision_arguments(parser)
    args = parser.parse_args()
    if args.max_batch_size < 1 or args.max_model_len < 2:
        parser.error("--max-batch-size must be positive and --max-model-len must be at least 2")
    options = resolve_lfm3_graph_options(args)
    engine = LFM3Engine.from_pretrained(
        args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        graph_options=options,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    engine.prepare_serving(max_batch_size=args.max_batch_size, reuse_prefixes=args.reuse_prefixes)
    server = LFM3Server(
        engine,
        tokenizer,
        args.model,
        args.revision,
        max_batch_size=args.max_batch_size,
        seed=args.seed,
        graph_options=options,
    )
    web.run_app(server.application(), host=args.host, port=args.port)
