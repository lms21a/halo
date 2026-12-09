"""Execution-grade on-policy train rollouts and build a Halo Offline GRPO JSONL dataset.

Grades multiple sampled completions per unique GCC training prompt (180 train functions, 467 unique
prompts) using the exact sandboxed GCC execution grader from ``pilot.py`` / ``build_sft.py``, then
emits:
  - ``offline-grpo-train.jsonl``: mixed-outcome groups in Halo ``OfflineGRPOTrainer`` format
    (``prompt``, ``completions``, ``rewards``) where passing completions get ``+1.0``, finished
    failures get ``0.0``, and length-capped completions get ``-0.25``. Degenerate all-pass and
    all-fail groups are excluded so wrong answers are never reinforced and passing answers are
    never penalized.
  - ``onpolicy-rsft-train.jsonl``: shortest passing on-policy trace per solved prompt.
  - ``rollout-grade-summary.json``: pass@1, pass@K, stage breakdown, and group statistics.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import struct
import sys
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from build_sft import MODULES, SEED, VARIANTS, partition
from corpus import cases
from isolation import CandidateError, link_reference, run_program
from pilot import CALLS, DRIVER, build_prompt, extract_first_c_block, grade_answer


def train_items():
    specs = [row for module in MODULES for row in module.items()]
    splits = partition(specs)
    return [item for item, _, _ in specs if splits[item.id] == "train"]


def _grade_one_train_function(item, prompts_by_id, rollouts_by_id, seed):
    stage = item.stage
    topic = item.category
    with tempfile.TemporaryDirectory(prefix="halo-train-grade-") as tmp:
        folder = Path(tmp)
        vectors = list(cases(item, seed))
        inputs = b"".join(struct.pack("<III", x, y, len(p)) + p for x, y, p in vectors)
        driver = DRIVER.read_text().replace("PILOT_PROTOTYPE", item.signature).replace("PILOT_CALL", CALLS[item.kind])
        previous = None
        graded_groups = []
        for variant in VARIANTS:
            row, obj = build_prompt(item, variant, folder)
            key = row["id"]
            if key not in rollouts_by_id:
                continue
            if prompts_by_id[key]["prompt_sha256"] != row["prompt_sha256"]:
                raise ValueError(f"prompt hash mismatch for {key}")
            try:
                original = link_reference(obj, driver, folder)
                expected = run_program(original, inputs, folder)
            except CandidateError as exc:
                raise RuntimeError(f"reference failed for {key}: {exc}") from exc
            if not vectors or len(expected) != len(vectors) * 84 or (previous is not None and previous != expected):
                raise RuntimeError(f"invalid or inconsistent reference output for {key}")
            previous = expected

            graded_rollouts = []
            for trace in rollouts_by_id[key]:
                if trace["prompt_sha256"] != row["prompt_sha256"]:
                    raise ValueError(f"trace prompt hash mismatch for {key} seed={trace.get('seed')}")
                raw_ans = trace.get("answer") or ""
                extracted = extract_first_c_block(raw_ans)
                if trace.get("finish_reason") == "length" and not extracted.strip():
                    verdict = {"status": "length_capped"}
                else:
                    verdict = grade_answer(extracted, item, driver, inputs, expected, folder)
                graded_rollouts.append(
                    {
                        "seed": trace.get("seed"),
                        "finish_reason": trace.get("finish_reason"),
                        "status": verdict["status"],
                        "completion_tokens": (trace.get("usage") or {}).get("completion_tokens", 0),
                        "reasoning": trace.get("reasoning") or "",
                        "answer": raw_ans,
                        "extracted_c": extracted,
                    }
                )
            graded_groups.append(
                {
                    "id": key,
                    "source_id": item.id,
                    "stage": stage,
                    "topic": topic,
                    "variant": variant,
                    "prompt_sha256": row["prompt_sha256"],
                    "prompt": row["prompt"],
                    "rollouts": graded_rollouts,
                }
            )
        return graded_groups


def build_datasets(
    prompts_path: Path,
    trace_paths: list[Path],
    out_dir: Path,
    seed: int,
    workers: int,
    length_cap_reward: float,
) -> dict:
    prompt_rows = [json.loads(line) for line in prompts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    prompts_by_id = {row["id"]: row for row in prompt_rows}

    rollouts_by_id: dict[str, list[dict]] = {row["id"]: [] for row in prompt_rows}
    for path in trace_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            tr = json.loads(line)
            if tr["id"] not in rollouts_by_id:
                raise ValueError(f"Unknown prompt id {tr['id']!r} in {path}")
            rollouts_by_id[tr["id"]].append(tr)

    k_counts = Counter(len(v) for v in rollouts_by_id.values())
    if len(k_counts) != 1:
        raise ValueError(f"Uneven rollout counts across prompts: {dict(k_counts)}")

    specs = train_items()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        nested = list(pool.map(lambda s: _grade_one_train_function(s, prompts_by_id, rollouts_by_id, seed), specs))

    groups = [g for sub in nested for g in sub]
    if len(groups) != len(prompts_by_id):
        missing = sorted(set(prompts_by_id) - {g["id"] for g in groups})
        raise RuntimeError(
            f"Expected {len(prompts_by_id)} train prompts, graded {len(groups)}; missing={missing[:10]}"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    grpo_rows = []
    rsft_rows = []
    outcome_counts: Counter[str] = Counter()
    group_buckets: Counter[str] = Counter()
    by_stage: dict[str, dict[str, int]] = {}
    total_rollouts = 0
    total_passed = 0
    solved_prompts = 0

    for g in sorted(groups, key=lambda x: x["id"]):
        st_key = str(g["stage"])
        st = by_stage.setdefault(
            st_key, {"prompts": 0, "rollouts": 0, "passed": 0, "solved_any": 0, "mixed_groups": 0, "all_pass": 0}
        )
        st["prompts"] += 1

        passing = []
        rewards = []
        completions = []
        for r in g["rollouts"]:
            total_rollouts += 1
            st["rollouts"] += 1
            is_pass = r["status"] == "passed" and r["finish_reason"] == "stop"
            if is_pass:
                outcome_counts["passed"] += 1
                total_passed += 1
                st["passed"] += 1
                passing.append(r)
                reward = 1.0
            elif r["finish_reason"] == "length":
                outcome_counts["length_capped"] += 1
                reward = length_cap_reward
            else:
                outcome_counts[r["status"]] += 1
                reward = 0.0
            rewards.append(reward)
            completions.append([{"role": "assistant", "reasoning_content": r["reasoning"], "content": r["answer"]}])

        n_pass = len(passing)
        if n_pass > 0:
            solved_prompts += 1
            st["solved_any"] += 1
            shortest = min(passing, key=lambda x: x["completion_tokens"] or 10**9)
            rsft_rows.append(
                {
                    "id": g["id"],
                    "source_id": g["source_id"],
                    "stage": g["stage"],
                    "topic": g["topic"],
                    "variant": g["variant"],
                    "prompt_sha256": g["prompt_sha256"],
                    "completion_tokens": shortest["completion_tokens"],
                    "messages": [
                        {"role": "user", "content": g["prompt"]},
                        {
                            "role": "assistant",
                            "reasoning_content": shortest["reasoning"],
                            "content": shortest["answer"],
                        },
                    ],
                }
            )

        if n_pass == 0:
            group_buckets["all_fail"] += 1
        elif n_pass == len(g["rollouts"]):
            group_buckets["all_pass"] += 1
            st["all_pass"] += 1
        else:
            group_buckets["mixed"] += 1
            st["mixed_groups"] += 1
            grpo_rows.append(
                {
                    "prompt": [{"role": "user", "content": g["prompt"]}],
                    "completions": completions,
                    "rewards": rewards,
                }
            )

    grpo_path = out_dir / "offline-grpo-train.jsonl"
    grpo_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in grpo_rows), encoding="utf-8")

    rsft_path = out_dir / "onpolicy-rsft-train.jsonl"
    rsft_path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rsft_rows), encoding="utf-8")

    summary = {
        "prompts_total": len(groups),
        "rollouts_per_prompt": next(iter(k_counts)),
        "rollouts_total": total_rollouts,
        "pass_at_1_rate": round(total_passed / max(total_rollouts, 1), 4),
        "pass_at_k_prompts": solved_prompts,
        "pass_at_k_rate": round(solved_prompts / max(len(groups), 1), 4),
        "outcomes": dict(outcome_counts),
        "group_buckets": dict(group_buckets),
        "offline_grpo_groups": len(grpo_rows),
        "offline_grpo_completions": sum(len(r["completions"]) for r in grpo_rows),
        "offline_grpo_sha256": hashlib.sha256(grpo_path.read_bytes()).hexdigest(),
        "onpolicy_rsft_rows": len(rsft_rows),
        "length_cap_reward": length_cap_reward,
        "by_stage": dict(sorted(by_stage.items())),
    }
    (out_dir / "rollout-grade-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prompts", type=Path, required=True)
    parser.add_argument("--traces", type=Path, nargs="+", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--length-cap-reward", type=float, default=-0.25)
    args = parser.parse_args()
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        parser.error("rollout grading requires x86-64 Linux")
    summary = build_datasets(
        prompts_path=args.prompts,
        trace_paths=args.traces,
        out_dir=args.out_dir,
        seed=args.seed,
        workers=args.workers,
        length_cap_reward=args.length_cap_reward,
    )
    sys.stdout.write(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
