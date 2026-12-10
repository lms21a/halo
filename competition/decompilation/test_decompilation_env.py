#!/usr/bin/env python
"""CPU tests for the execution-verified decompilation environment, StableReinforce YAML config, and Modal proxy."""

from __future__ import annotations

import json
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import requests

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DECOMP_DIR = Path(__file__).resolve().parent
for _path in (str(_REPO_ROOT), str(_DECOMP_DIR)):
    if _path not in sys.path:
        sys.path.insert(0, _path)

import build_sft  # noqa: E402
from competition.decompilation.decompilation_env import (  # noqa: E402
    DecompilationEnvironment,
    register_decompilation_environment,
)
from competition.decompilation.modal_proxy import ModalAuthReverseProxy  # noqa: E402
from competition.decompilation.rl_pool import all_items as load_rl_pool_items  # noqa: E402
from competition.decompilation.train_stablereinforce import extract_init_adapter_arg  # noqa: E402

from halo.configs.grpo import HaloGRPOConfig  # noqa: E402
from halo.configs.grpo_environmental import AsyncRolloutConfig, EnvironmentalGRPOScriptArguments, EnvironmentConfig  # noqa: E402
from halo.configs.parallelism_arguments import ParallelismArguments  # noqa: E402
from halo.configs.parser import HaloArgumentParser  # noqa: E402
from halo.configs.script_arguments import ModelArguments  # noqa: E402
from halo.environments.registry import _environment_registry, build_environment  # noqa: E402
from halo.trainers.grpo.environmental.environmental_rules import (  # noqa: E402
    reject_batch_baseline_reasoning_terms,
    reject_unread_grpo_knobs,
    reject_unsupported_score_centering,
    reject_unsupported_score_centering_loss,
)
from halo.trainers.grpo.grpo_rules import reject_invalid_advantage_baseline  # noqa: E402

pytestmark = pytest.mark.cpu


@pytest.fixture
def isolated_registry():
    before = dict(_environment_registry)
    yield
    for name in set(_environment_registry) - set(before):
        del _environment_registry[name]
    _environment_registry.update({k: v for k, v in before.items() if _environment_registry.get(k) is not v})


def _first_train_and_val_specs():
    specs = [row for module in build_sft.MODULES for row in module.items()]
    splits = build_sft.partition(specs)
    train_item = next(item for item, _, _ in specs if splits[item.id] == "train")
    val_item = next(item for item, _, _ in specs if splits[item.id] == "validation")
    return train_item, val_item


def test_decompilation_env_grades_pass_fail_compile_and_truncation(isolated_registry):
    register_decompilation_environment()
    env = build_environment(
        "decompilation",
        EnvironmentConfig(environment_type="decompilation", max_turns=1).to_env_config(),
    )
    assert isinstance(env, DecompilationEnvironment)
    env.verify_backend()

    train_item, _ = _first_train_and_val_specs()
    prompt_id = f"{train_item.id}-gcc-O2"

    # 1. Exact gold C inside a markdown fence -> pass (1.0)
    ids, _ = env.reset(["Recover this function"], [{"id": prompt_id}])
    step = env.step(ids, [f"Here is the C11 code:\n```c\n{train_item.source}\n```\n"], [{}])[0]
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == 1.0
    metrics = env.rollout_metrics(step.trajectory)
    assert metrics["outcome/passed"] == 1.0
    assert metrics["outcome/compile_error"] == 0.0
    assert step.trajectory.info["slices"]["variant"] == "gcc-O2"

    # 2. Syntax error -> compile_error (0.0)
    ids, _ = env.reset(["Recover this function"], [{"id": prompt_id}])
    step = env.step(ids, ["```c\nthis is not valid C;\n```"], [{}])[0]
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == 0.0
    assert env.rollout_metrics(step.trajectory)["outcome/compile_error"] == 1.0

    # 3. Compiles cleanly but always returns 0 -> wrong_output (0.0)
    wrong_body = f"{train_item.signature} {{ return 0; }}"
    ids, _ = env.reset(["Recover this function"], [{"id": prompt_id}])
    step = env.step(ids, [f"```c\n{wrong_body}\n```"], [{}])[0]
    assert step.done and not step.truncated
    assert step.trajectory.total_reward == 0.0
    assert env.rollout_metrics(step.trajectory)["outcome/wrong_output"] == 1.0

    # 4. Length-capped turn -> 0.0 (default penalty 0.0), truncated=True
    ids, _ = env.reset(["Recover this function"], [{"id": prompt_id}])
    step = env.step(ids, ["partial output"], [{"finish_reason": "length"}])[0]
    assert step.done and step.truncated
    assert step.trajectory.total_reward == 0.0
    assert env.rollout_metrics(step.trajectory)["outcome/length_capped"] == 1.0


def test_decompilation_env_length_cap_penalty_shaping():
    env = DecompilationEnvironment(length_cap_penalty=0.25)
    train_item, _ = _first_train_and_val_specs()
    ids, _ = env.reset(["Recover this function"], [{"id": f"{train_item.id}-gcc-O0"}])
    step = env.step(ids, ["cut off"], [{"finish_reason": "length"}])[0]
    assert step.done and step.truncated
    assert step.trajectory.total_reward == pytest.approx(-0.25)


def test_decompilation_env_refuses_validation_and_heldout_items():
    env = DecompilationEnvironment()
    _, val_item = _first_train_and_val_specs()
    # Admits all 420 GCC train functions (180 sft_train + 240 rl_pool)
    assert len(env._train_specs) == 420
    with pytest.raises(ValueError, match="non-training item"):
        env.reset(["Recover this function"], [{"id": f"{val_item.id}-gcc-O2"}])
    with pytest.raises(ValueError, match="non-training item"):
        env.reset(["Recover this function"], [{"id": "hg01-gcc-O2"}])
    with pytest.raises(ValueError, match="non-training item"):
        env.reset(["Recover this function"], [{"id": "h01-gcc-O2"}])
    # Refuses Clang variants to preserve GCC-only training transfer
    with pytest.raises(ValueError, match="unknown variant"):
        env.reset(["Recover this function"], [{"id": "r001-clang-O2"}])
    with pytest.raises(ValueError, match="context\\['id'\\]"):
        env.reset(["Recover this function"], [{}])


def test_decompilation_env_grades_rl_pool_item_across_new_gcc_variants():
    env = DecompilationEnvironment()
    rl_item = load_rl_pool_items()[0]
    for variant in ("gcc-O1", "gcc-Os"):
        ids, _ = env.reset(["Recover this function"], [{"id": f"{rl_item.id}-{variant}"}])
        step = env.step(ids, [f"```c\n{rl_item.source}\n```"], [{}])[0]
        assert step.done and not step.truncated
        assert step.trajectory.total_reward == 1.0
        assert step.trajectory.info["slices"]["variant"] == variant


def test_extract_init_adapter_arg():
    adapter, rest = extract_init_adapter_arg(["cfg.yaml", "--init_adapter=/mnt/halo/ckpt", "--max_steps=2"])
    assert adapter == "/mnt/halo/ckpt"
    assert rest == ["cfg.yaml", "--max_steps=2"]
    adapter2, rest2 = extract_init_adapter_arg(["cfg.yaml", "--init_adapter", "/mnt/halo/ckpt2", "--seed=7"])
    assert adapter2 == "/mnt/halo/ckpt2"
    assert rest2 == ["cfg.yaml", "--seed=7"]


@pytest.mark.parametrize(
    "recipe_name",
    [
        "muse-glimmer-30b-decompilation-stablereinforce.yaml",
        "muse-glimmer-30b-decompilation-stablereinforce-opt.yaml",
    ],
)
def test_stablereinforce_yaml_recipe_parses_and_passes_all_gates(isolated_registry, recipe_name):
    register_decompilation_environment()
    recipe = _DECOMP_DIR / recipe_name
    parser = HaloArgumentParser(
        (
            EnvironmentalGRPOScriptArguments,
            EnvironmentConfig,
            AsyncRolloutConfig,
            HaloGRPOConfig,
            ModelArguments,
            ParallelismArguments,
        )
    )
    values = parser.load_values([str(recipe), "--use_cpu=true", "--bf16=false"])
    args, env_cfg, async_cfg, grpo_cfg, model_cfg, dist_args = parser.parse_dict(values)

    assert async_cfg.advantage_baseline == "batch"
    assert grpo_cfg.num_generations == 1
    assert grpo_cfg.generation_batch_size == 48
    assert async_cfg.score_centering_top_k == 32
    assert async_cfg.score_centering_weights == "mis"
    assert async_cfg.rollout_adapter_sync is True
    assert async_cfg.rollout_adapter_skip_base_push is True
    assert model_cfg.model_name_or_path == "meta-models/Muse-Glimmer-30B"
    assert dist_args.expert_parallel_size == 1
    assert "id" in (args.context_fields or [])

    env = build_environment(env_cfg.environment_type, env_cfg.to_env_config())
    reject_unsupported_score_centering(async_cfg)
    reject_unsupported_score_centering_loss(async_cfg.score_centering_top_k, grpo_cfg, misaligned_accumulation=False)
    reject_invalid_advantage_baseline(
        async_cfg.advantage_baseline,
        grpo_cfg,
        drop_degenerate_groups=async_cfg.drop_degenerate_groups,
        use_maxrl=async_cfg.use_maxrl,
        dp_world_size=1,
    )
    reject_batch_baseline_reasoning_terms(async_cfg, env, price_on=False)
    reject_unread_grpo_knobs(grpo_cfg)


def test_modal_auth_reverse_proxy_injects_headers_and_follows_303_redirects():
    seen_auth: list[tuple[str, str, str, str]] = []

    class _FakeModalEdge(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            pass

        def _check_auth(self) -> bool:
            key = self.headers.get("Modal-Key", "")
            secret = self.headers.get("Modal-Secret", "")
            seen_auth.append((self.command, self.path, key, secret))
            if key != "wk-test" or secret != "ws-test":
                self.send_response(401)
                self.end_headers()
                return False
            return True

        def do_POST(self) -> None:
            if not self._check_auth():
                return
            length = int(self.headers.get("Content-Length", "0") or "0")
            _ = self.rfile.read(length)
            # Simulate Modal's >150s 303 See Other redirect to a result URL
            self.send_response(303)
            self.send_header("Location", "/result/abc123")
            self.end_headers()

        def do_GET(self) -> None:
            if not self._check_auth():
                return
            if self.path == "/result/abc123":
                payload = json.dumps({"ok": True, "source": "after-303"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return
            self.send_response(404)
            self.end_headers()

    upstream = ThreadingHTTPServer(("127.0.0.1", 0), _FakeModalEdge)
    upstream_thread = threading.Thread(target=upstream.serve_forever, daemon=True)
    upstream_thread.start()
    proxy = ModalAuthReverseProxy(
        f"http://127.0.0.1:{upstream.server_address[1]}",
        modal_key="wk-test",
        modal_secret="ws-test",
        listen_port=0,
    )
    proxy.start()
    try:
        resp = requests.post(f"{proxy.local_url}/v1/chat/completions", json={"prompt": "hi"}, timeout=5)
        assert resp.status_code == 200
        assert resp.json() == {"ok": True, "source": "after-303"}
        assert seen_auth == [
            ("POST", "/v1/chat/completions", "wk-test", "ws-test"),
            ("GET", "/result/abc123", "wk-test", "ws-test"),
        ]
    finally:
        proxy.stop()
        upstream.shutdown()
        upstream.server_close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
