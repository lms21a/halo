"""Filter GLM-5.4 decompilation SFT traces for length budget and fluent reasoning style.

Drops two failure-inducing subsets identified from run1 validation diagnostics:
1. Overlong traces whose rendered Muse-Glimmer assistant completion exceeds ``--max-assistant-tokens``
   (default 13,312, leaving >=3,072 tokens of headroom below the 16,384 eval cap).
2. Broken-English telegraphic traces (e.g. ``We need analyze assembly...``, ``We have lots token budget``)
   that correlated with lower validation pass rates and 16k reasoning overruns.

Example:
    python competition/decompilation/filter_sft_traces.py \
      --input /path/to/gcc-decompilation-glm54-sft-v1/data/train.parquet \
      --output /tmp/gcc-decompilation-glm54-sft-v1-curated/train.parquet \
      --tokenizer /path/to/Muse-Glimmer-30B/tokenizer.json \
      --chat-template jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq
from jinja2 import Environment
from tokenizers import Tokenizer


def is_telegraphic_reasoning(reasoning: str) -> bool:
    text = (reasoning or "").lstrip()
    head = text[:200]
    return (
        ("We need " in head[:20] and not head.startswith("We need to "))
        or head.startswith("I need analyze")
        or "We have lots token budget" in text[:400]
    )


def filter_parquet(
    input_path: Path,
    output_path: Path,
    tokenizer_path: Path,
    chat_template_path: Path,
    max_assistant_tokens: int,
    drop_telegraphic: bool,
) -> dict:
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    template = Environment().from_string(chat_template_path.read_text(encoding="utf-8"))

    table = pq.read_table(input_path)
    rows = table.to_pylist()
    keep_indices: list[int] = []
    dropped_length = 0
    dropped_telegraphic = 0
    kept_asst_lens: list[int] = []
    kept_full_lens: list[int] = []

    for idx, row in enumerate(rows):
        reasoning = row["messages"][1].get("reasoning_content") or ""
        if drop_telegraphic and is_telegraphic_reasoning(reasoning):
            dropped_telegraphic += 1
            continue
        full_txt = template.render(
            messages=row["messages"], bos_token="<|begin_of_text|>", add_generation_prompt=False
        )
        prompt_txt = template.render(
            messages=[row["messages"][0]], bos_token="<|begin_of_text|>", add_generation_prompt=True
        )
        full_n = len(tokenizer.encode(full_txt, add_special_tokens=False).ids)
        prompt_n = len(tokenizer.encode(prompt_txt, add_special_tokens=False).ids)
        asst_n = full_n - prompt_n
        if asst_n > max_assistant_tokens:
            dropped_length += 1
            continue
        keep_indices.append(idx)
        kept_asst_lens.append(asst_n)
        kept_full_lens.append(full_n)

    filtered = table.take(pa.array(keep_indices, type=pa.int64()))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(filtered, output_path)

    kept_rows = [rows[i] for i in keep_indices]
    kept_asst_sorted = sorted(kept_asst_lens)
    summary = {
        "input_path": str(input_path),
        "output_path": str(output_path),
        "output_sha256": hashlib.sha256(output_path.read_bytes()).hexdigest(),
        "max_assistant_tokens": max_assistant_tokens,
        "drop_telegraphic": drop_telegraphic,
        "input_rows": len(rows),
        "kept_rows": len(kept_rows),
        "dropped_telegraphic": dropped_telegraphic,
        "dropped_length": dropped_length,
        "kept_functions": len({r["source_id"] for r in kept_rows}),
        "total_functions": len({r["source_id"] for r in rows}),
        "assistant_tokens_total": sum(kept_asst_lens),
        "full_tokens_total": sum(kept_full_lens),
        "assistant_tokens_p50": kept_asst_sorted[len(kept_asst_sorted) // 2],
        "assistant_tokens_p90": kept_asst_sorted[int(len(kept_asst_sorted) * 0.9)],
        "assistant_tokens_max": max(kept_asst_lens),
        "full_tokens_max": max(kept_full_lens),
        "by_stage": dict(sorted(Counter(r["stage"] for r in kept_rows).items())),
        "by_variant": dict(sorted(Counter(r["variant"] for r in kept_rows).items())),
    }
    manifest_path = output_path.parent / "filter-summary.json"
    manifest_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--tokenizer", type=Path, required=True)
    parser.add_argument("--chat-template", type=Path, required=True)
    parser.add_argument("--max-assistant-tokens", type=int, default=13312)
    parser.add_argument("--keep-telegraphic", action="store_true")
    args = parser.parse_args()
    summary = filter_parquet(
        input_path=args.input,
        output_path=args.output,
        tokenizer_path=args.tokenizer,
        chat_template_path=args.chat_template,
        max_assistant_tokens=args.max_assistant_tokens,
        drop_telegraphic=not args.keep_telegraphic,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
