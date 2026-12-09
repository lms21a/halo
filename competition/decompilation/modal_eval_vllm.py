"""Run concurrent vLLM inference on Modal for Muse-Glimmer-30B base and LoRA adapters.

Serves the pinned base checkpoint and one or more LoRA checkpoints from one vLLM instance on a single
B200 using ``public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0`` (reads the cached base model and saved
adapters directly from Modal Volume v2 ``halo-decompilation-runs``).

Validation sweep (base + epochs 1, 2, 3 on the 60 GCC validation prompts):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/decompilation/modal_eval_vllm.py \
      --prompts /mnt/halo/datasets/gcc-decompilation-glm54-sft-v1/validation-prompts.jsonl \
      --out-dir /mnt/halo/evals/val-sweep-run1 \
      --loras "ep1=/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-lora-run1/checkpoint-58,ep2=/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-lora-run1/checkpoint-116,ep3=/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-lora-run1/checkpoint-174" \
      --seeds "42"

Held-out 3-seed evaluation (base + selected adapter on the 320 frozen held-out prompts):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/decompilation/modal_eval_vllm.py \
      --prompts /mnt/halo/datasets/hf-heldout-decompilation-v1/data/test.jsonl \
      --out-dir /mnt/halo/evals/heldout-run1 \
      --loras "lora=/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-lora-run1/checkpoint-116" \
      --seeds "42,43,44"
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.error import URLError
from urllib.request import Request, urlopen

import modal

BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
DEFAULT_CHAT_TEMPLATE = (
    "/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-lora-run1/checkpoint-174/chat_template.jinja"
)
VOLUME_NAME = os.environ.get("MODAL_HALO_VOLUME", "halo-decompilation-runs")
GPU_SPEC = os.environ.get("MODAL_EVAL_GPU", "B200")
VLLM_IMAGE_TAG = os.environ.get("MODAL_VLLM_IMAGE", "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")

app = modal.App("halo-muse-glimmer-decompilation-vllm-eval")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Keep the image's PYTHONPATH intact so Halo's vLLM sitecustomize patches load; install modal into the image
# so Modal's own dependencies resolve on Image Builder 2025.06 (human-docs/modal.md#serving-with-vllm).
vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "VLLM_SERVER_DEV_MODE": "0",
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
)


def _log(msg: str) -> None:
    sys.stdout.write(msg + "\n")
    sys.stdout.flush()


def _parse_lora_specs(loras: str) -> list[tuple[str, str]]:
    if not loras.strip():
        return []
    specs = []
    for entry in loras.split(","):
        entry = entry.strip()
        if not entry:
            continue
        if "=" not in entry:
            raise ValueError(f"Expected name=path in --loras, got {entry!r}")
        name, path = entry.split("=", 1)
        specs.append((name.strip(), path.strip()))
    return specs


def _wait_for_vllm(proc: subprocess.Popen, log_path: Path, port: int, timeout_s: int = 600) -> None:
    url = f"http://127.0.0.1:{port}/health"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = log_path.read_text(errors="replace")[-4000:] if log_path.is_file() else ""
            raise RuntimeError(f"vLLM exited with code {proc.returncode} during startup:\n{tail}")
        try:
            with urlopen(url, timeout=5) as resp:
                if resp.status == 200:
                    return
        except (URLError, OSError):
            pass
        time.sleep(3)
    tail = log_path.read_text(errors="replace")[-4000:] if log_path.is_file() else ""
    raise TimeoutError(f"vLLM did not report healthy within {timeout_s}s:\n{tail}")


def _complete_one(
    row: dict,
    model_name: str,
    seed: int,
    temperature: float,
    max_tokens: int,
    port: int,
    request_timeout: float,
) -> tuple[dict, dict]:
    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": row["prompt"]}],
        "temperature": temperature,
        "max_tokens": max_tokens,
        "seed": seed,
        "n": 1,
    }
    body = json.dumps(payload).encode("utf-8")
    url = f"http://127.0.0.1:{port}/v1/chat/completions"
    last_err: Exception | None = None
    for attempt in range(3):
        try:
            req = Request(url, body, {"Content-Type": "application/json"})
            with urlopen(req, timeout=request_timeout) as resp:
                result = json.load(resp)
            choice = result["choices"][0]
            msg = choice["message"]
            finish_reason = choice.get("finish_reason")
            content = msg.get("content")
            if content is None:
                content = ""
            reasoning = msg.get("reasoning") or msg.get("reasoning_content") or ""
            answer_row = {
                "id": row["id"],
                "prompt_sha256": row["prompt_sha256"],
                "answer": content,
            }
            trace_row = {
                "id": row["id"],
                "prompt_sha256": row["prompt_sha256"],
                "model": model_name,
                "seed": seed,
                "finish_reason": finish_reason,
                "answer": content,
                "reasoning": reasoning,
                "usage": result.get("usage", {}),
            }
            return answer_row, trace_row
        except Exception as exc:
            last_err = exc
            time.sleep(2 * (attempt + 1))
    raise RuntimeError(f"Request failed for {model_name} / {row['id']} after 3 attempts: {last_err}")


@app.function(
    image=vllm_image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=[modal.Secret.from_name(os.environ.get("MODAL_HF_SECRET", "huggingface-secret"))],
    timeout=4 * 3600,
)
def run_eval(
    prompts_path: str,
    out_dir: str,
    loras: str = "",
    include_base: bool = True,
    seeds: str = "42",
    temperature: float = 1.0,
    max_tokens: int = 16384,
    max_model_len: int = 40960,
    max_lora_rank: int = 64,
    concurrency: int = 32,
    chat_template: str = DEFAULT_CHAT_TEMPLATE,
    request_timeout: float = 900.0,
) -> dict:
    Path("/mnt/halo/tmp").mkdir(parents=True, exist_ok=True)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    prompt_file = Path(prompts_path)
    if not prompt_file.is_file():
        raise FileNotFoundError(f"Prompts JSONL not found on volume: {prompt_file}")
    if not Path(chat_template).is_file():
        raise FileNotFoundError(f"Chat template not found on volume: {chat_template}")

    rows = [json.loads(line) for line in prompt_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    lora_specs = _parse_lora_specs(loras)
    for name, path in lora_specs:
        if not Path(path).is_dir():
            raise FileNotFoundError(f"LoRA directory for {name!r} not found: {path}")

    seed_list = [int(s.strip()) for s in seeds.split(",") if s.strip()]
    targets: list[tuple[str, str]] = []
    if include_base:
        targets.append(("base", BASE_MODEL))
    for name, _ in lora_specs:
        targets.append((name, name))
    if not targets:
        raise ValueError("Nothing to evaluate: enable --include-base or pass --loras")

    port = 8000
    cmd = [
        "vllm",
        "serve",
        BASE_MODEL,
        "--revision",
        BASE_REVISION,
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--dtype",
        "auto",
        "--gpu-memory-utilization",
        "0.90",
        "--max-model-len",
        str(max_model_len),
        "--enable-prefix-caching",
        "--reasoning-parser",
        "muse_glimmer",
        "--chat-template",
        chat_template,
    ]
    if lora_specs:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                str(max_lora_rank),
                "--max-loras",
                str(max(len(lora_specs), 1)),
                "--lora-modules",
                *[f"{name}={path}" for name, path in lora_specs],
            ]
        )

    vllm_log = out / "vllm-server.log"
    _log(f"Starting vLLM for {len(rows)} prompts x {len(targets)} models x {len(seed_list)} seeds")
    _log("Command: " + " ".join(cmd))
    t0 = time.monotonic()
    summary: dict[str, dict] = {}
    with vllm_log.open("w", encoding="utf-8") as log_handle:
        proc = subprocess.Popen(cmd, stdout=log_handle, stderr=subprocess.STDOUT)
        try:
            _wait_for_vllm(proc, vllm_log, port)
            _log(f"vLLM healthy after {time.monotonic() - t0:.1f}s")

            for label, model_name in targets:
                for seed in seed_list:
                    tag = f"{label}-seed{seed}"
                    answers_file = out / f"{tag}-answers.jsonl"
                    traces_file = out / f"{tag}-traces.jsonl"
                    t_batch = time.monotonic()
                    answers_by_id: dict[str, dict] = {}
                    traces_by_id: dict[str, dict] = {}
                    done = 0
                    with ThreadPoolExecutor(max_workers=concurrency) as pool:
                        futs = {
                            pool.submit(
                                _complete_one,
                                row,
                                model_name,
                                seed,
                                temperature,
                                max_tokens,
                                port,
                                request_timeout,
                            ): row["id"]
                            for row in rows
                        }
                        for fut in as_completed(futs):
                            ans, tr = fut.result()
                            answers_by_id[ans["id"]] = ans
                            traces_by_id[tr["id"]] = tr
                            done += 1
                            if done % 20 == 0 or done == len(rows):
                                _log(f"[{tag}] {done}/{len(rows)} ({time.monotonic() - t_batch:.1f}s)")

                    ordered_answers = [answers_by_id[r["id"]] for r in rows]
                    ordered_traces = [traces_by_id[r["id"]] for r in rows]
                    answers_file.write_text(
                        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered_answers),
                        encoding="utf-8",
                    )
                    traces_file.write_text(
                        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered_traces),
                        encoding="utf-8",
                    )
                    stops = sum(1 for r in ordered_traces if r["finish_reason"] == "stop")
                    lengths = sum(1 for r in ordered_traces if r["finish_reason"] == "length")
                    empty_ans = sum(1 for r in ordered_answers if not r["answer"].strip())
                    comp_toks = sum(r["usage"].get("completion_tokens", 0) for r in ordered_traces)
                    elapsed = time.monotonic() - t_batch
                    summary[tag] = {
                        "model": model_name,
                        "seed": seed,
                        "prompts": len(rows),
                        "stop": stops,
                        "length_capped": lengths,
                        "empty_answer": empty_ans,
                        "completion_tokens": comp_toks,
                        "seconds": round(elapsed, 1),
                        "tok_per_s": round(comp_toks / max(elapsed, 0.1), 1),
                        "answers_file": str(answers_file),
                    }
                    _log(f"[{tag}] DONE: {json.dumps(summary[tag])}")
                    volume.commit()
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
            (out / "generation-summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
            volume.commit()
    return summary


@app.local_entrypoint()
def main(
    prompts: str,
    out_dir: str,
    loras: str = "",
    include_base: bool = True,
    seeds: str = "42",
    temperature: float = 1.0,
    max_tokens: int = 16384,
    max_model_len: int = 40960,
    max_lora_rank: int = 64,
    concurrency: int = 32,
    chat_template: str = DEFAULT_CHAT_TEMPLATE,
) -> None:
    result = run_eval.remote(
        prompts_path=prompts,
        out_dir=out_dir,
        loras=loras,
        include_base=include_base,
        seeds=seeds,
        temperature=temperature,
        max_tokens=max_tokens,
        max_model_len=max_model_len,
        max_lora_rank=max_lora_rank,
        concurrency=concurrency,
        chat_template=chat_template,
    )
    sys.stdout.write(json.dumps(result, indent=2) + "\n")
