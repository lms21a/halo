#!/usr/bin/env python
"""Generate and score LFM3 token sequences with the native single-GPU actor."""

import argparse
import json

from transformers import AutoTokenizer

from halo.entrypoints.lfm3_arguments import add_lfm3_precision_arguments, resolve_lfm3_graph_options
from halo.inference.lfm3.engine import LFM3Engine


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", help="A local LFM3 safetensors checkpoint or a public Hub ID")
    parser.add_argument("--revision", help="Hub commit or tag for both weights and tokenizer")
    parser.add_argument("--prompt", action="append", required=True, help="Plain text prompt; repeat to batch")
    parser.add_argument("--completion", action="append", help="Score one supplied continuation per prompt")
    parser.add_argument("--max-model-len", type=int, default=4096)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top-k", type=int, default=0)
    parser.add_argument("--top-p", type=float, default=1.0)
    parser.add_argument("--min-p", type=float, default=0.0)
    parser.add_argument("--repetition-penalty", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-return-sequences", type=int, default=1)
    add_lfm3_precision_arguments(parser)
    args = parser.parse_args()
    if args.completion is not None and len(args.completion) != len(args.prompt):
        parser.error("Supply one completion per prompt for scoring")
    engine = LFM3Engine.from_pretrained(
        args.model,
        revision=args.revision,
        max_model_len=args.max_model_len,
        graph_options=resolve_lfm3_graph_options(args),
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    prompts = [tokenizer.encode(prompt, add_special_tokens=True) for prompt in args.prompt]
    if args.completion is not None:
        completions = [tokenizer.encode(text, add_special_tokens=False) for text in args.completion]
        scores = engine.score_completions(prompts, completions)
        for ids, row in zip(completions, scores, strict=True):
            print(json.dumps({"token_ids": ids, "logprobs": row}))
        return
    outputs = engine.generate_batch(
        prompts,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k,
        top_p=args.top_p,
        min_p=args.min_p,
        repetition_penalty=args.repetition_penalty,
        seed=args.seed,
        num_return_sequences=args.num_return_sequences,
    )
    for row in outputs:
        print(
            json.dumps(
                {
                    "text": tokenizer.decode(row.token_ids),
                    "token_ids": row.token_ids,
                    "logprobs": row.logprobs,
                    "finish_reason": row.finish_reason,
                },
                ensure_ascii=False,
            )
        )


if __name__ == "__main__":
    main()
