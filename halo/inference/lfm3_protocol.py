"""Sampling options and LFM3's text and tool-call response formats."""

import contextlib
import json
import math
import re
from dataclasses import dataclass
from uuid import uuid4

LFM3_PROTOCOL = "halo-native-lfm3/1"

_TOOL_CALL = re.compile(r"<tool_call>\s*<function=([^<>\s]+)>(.*?)</function>\s*</tool_call>", re.DOTALL)
_PARAMETER = re.compile(r"<parameter=([^<>\s]+)>(.*?)</parameter>", re.DOTALL)


@dataclass(frozen=True)
class SamplingOptions:
    max_new_tokens: int
    temperature: float
    top_p: float
    top_k: int
    min_p: float
    repetition_penalty: float
    stop_token_ids: tuple[int, ...]
    top_logprobs: int

    @classmethod
    def from_request(cls, body: dict, *, chat: bool, eos_token_id: int, vocab_size: int):
        if body.get("n", 1) != 1 or body.get("stream") or body.get("stop"):
            raise ValueError("Use one non-streaming completion and stop_token_ids with the native LFM3 actor")
        stops = body.get("stop_token_ids", [])
        if not isinstance(stops, list) or any(type(i) is not int or not 0 <= i < vocab_size for i in stops):
            raise ValueError("stop_token_ids must be a list of vocabulary IDs")
        if not body.get("ignore_eos"):
            stops = [*stops, eos_token_id]
        count = body.get("top_logprobs", 0) if chat else body.get("logprobs", 0)
        result = cls(
            body.get("max_tokens", 16),
            body.get("temperature", 1.0),
            body.get("top_p", 1.0),
            body.get("top_k", -1),
            body.get("min_p", 0.0),
            body.get("repetition_penalty", 1.0),
            tuple(sorted(set(stops))),
            count or 0,
        )
        if type(result.max_new_tokens) is not int or result.max_new_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        if type(result.top_k) is not int or not (result.top_k == -1 or 1 <= result.top_k <= vocab_size):
            raise ValueError("top_k must be -1 or a count within the vocabulary")
        if type(result.top_logprobs) is not int or not 0 <= result.top_logprobs <= min(20, vocab_size):
            raise ValueError("Request between 0 and 20 top log-probabilities per token")
        if not (
            math.isfinite(result.temperature)
            and result.temperature >= 0
            and 0 < result.top_p <= 1
            and 0 <= result.min_p <= 1
            and math.isfinite(result.repetition_penalty)
            and result.repetition_penalty > 0
        ):
            raise ValueError("Invalid sampling temperature, top_p, min_p or repetition_penalty")
        return result


def _tool_arguments(body: str, schema: dict) -> dict | None:
    arguments = {}
    pos = 0
    for parameter in _PARAMETER.finditer(body):
        name, value = parameter.groups()
        if body[pos : parameter.start()].strip() or name in arguments:
            return None
        pos = parameter.end()
        value = value.removeprefix("\n").removesuffix("\n")
        if schema.get(name, {}).get("type") != "string":
            with contextlib.suppress(ValueError):
                value = json.loads(value)
        arguments[name] = value
    return None if body[pos:].strip() else arguments


def parse_lfm3_message(text: str, *, thinking: bool, tools: list[dict]) -> dict:
    """Split model reasoning from its answer and parse complete tool calls outside the reasoning block."""
    message = {"role": "assistant", "content": text}
    if thinking or text.startswith("<think>"):
        reasoning, closed, answer = text.removeprefix("<think>").partition("</think>")
        message["reasoning_content"] = reasoning
        text = answer if closed else ""
        message["content"] = text
    if not tools:
        return message
    schemas = {
        tool["function"]["name"]: tool["function"].get("parameters", {}).get("properties", {}) for tool in tools
    }
    calls, visible, pos = [], [], 0
    for match in _TOOL_CALL.finditer(text):
        name, body = match.groups()
        arguments = _tool_arguments(body, schemas.get(name, {}))
        if arguments is None:
            continue
        visible.append(text[pos : match.start()])
        pos = match.end()
        calls.append(
            {
                "id": f"call_{uuid4().hex}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)},
            }
        )
    if calls:
        message["content"] = ("".join(visible) + text[pos:]).strip()
        message["tool_calls"] = calls
    return message
