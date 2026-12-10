#!/usr/bin/env python
"""StableReinforce / FlashREINFORCE components in Halo GRPO: HaloGRPOConfig (num_generations=1), batch-centered
advantages, standalone token MIS, Bernoulli KL trust gate, sampled score-centering estimator, MIS-SC metrics,
construction gates, and HTTP-only launch-base adapter sync."""

from __future__ import annotations

import ast
import inspect
import math
import textwrap
from collections import defaultdict
from types import SimpleNamespace

import pytest
import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3Config, Qwen3ForCausalLM

from halo.configs.grpo import HaloGRPOConfig, ScoreCenteringConfig
from halo.configs.grpo_environmental import AsyncRolloutConfig, ISRMaskConfig
from halo.trainers.grpo.environmental.environmental_rules import (
    reject_batch_baseline_reasoning_terms,
    reject_inert_isr_stages,
)
from halo.trainers.grpo.environmental.loss.centered_scoring import ScoreCenteringMixin
from halo.trainers.grpo.grpo_rules import reject_invalid_advantage_baseline
from halo.trainers.grpo.objective.advantages import batch_centered_advantages
from halo.trainers.grpo.objective.logratio import (
    BERNOULLI_KL_REJECTED_FRAC_KEY,
    MIS_MASKED_FRAC_KEY,
    apply_is_masks,
    sampled_action_kl,
    traj_mean_bernoulli_kl,
)
from halo.trainers.grpo.objective.loss_inputs import IS_SAMPLING_LOGPS_KEY, ZERO_ADVANTAGE_FRAC_KEY
from halo.trainers.grpo.objective.score_centering import TOPK_IDS_KEY, TOPK_LOGPS_KEY, centered_logps
from halo.trainers.grpo.online import DistributedOnlineGRPOTrainer
from halo.trainers.grpo.rollout.adapter_sync import AdapterSync, resolve_adapter_serving
from halo.trainers.grpo.rollout.weight_push import pushes_base
from halo.trainers.metrics.world_metrics import WorldMetrics
from halo.weight_sync.adapter_routes import AdapterRoutes
from halo.weight_sync.adapter_servers import AdapterServers
from halo.weight_sync.adapter_versions import AdapterVersions
from halo.weight_sync.clients.base import ServedBase
from halo.weight_sync.clients.sglang import SGLangWeightSyncClient
from tests.common.fake_engines import FakeSGLangServer
from tests.common.repo import load_script_module

pytestmark = pytest.mark.cpu


def _halo_grpo_config(tmp_path, **overrides) -> HaloGRPOConfig:
    defaults = {
        "output_dir": str(tmp_path / "out"),
        "bf16": False,
        "use_cpu": True,
        "report_to": [],
    }
    defaults.update(overrides)
    return HaloGRPOConfig(**defaults)


def _tiny_peft_qwen3() -> torch.nn.Module:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=64,
    )
    model = get_peft_model(
        Qwen3ForCausalLM(cfg), LoraConfig(r=8, lora_alpha=16, target_modules=["q_proj", "v_proj"])
    ).to(torch.bfloat16)
    for name, param in model.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(param, std=0.05)
    return model


# ---------------------------------------------------------------------------
# 1. HaloGRPOConfig: num_generations == 1 admission
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"num_generations": 1, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 4},
        {"num_generations": 1, "per_device_train_batch_size": 1, "gradient_accumulation_steps": 3},  # odd batch size
        {"num_generations": 1, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 1},
        {"num_generations": 1, "per_device_train_batch_size": 1, "generation_batch_size": 5},
        {
            "num_generations": 1,
            "per_device_train_batch_size": 1,
            "gradient_accumulation_steps": 4,
            "eval_strategy": "steps",
            "per_device_eval_batch_size": 3,
        },
    ],
)
def test_halo_grpo_config_admits_num_generations_1_when_batch_at_least_2(tmp_path, overrides):
    cfg = _halo_grpo_config(tmp_path, **overrides)
    assert cfg.num_generations == 1
    assert cfg.generation_batch_size >= 2
    assert cfg.num_generations_eval is None


def test_halo_grpo_config_refuses_num_generations_1_with_batch_size_1(tmp_path):
    with pytest.raises(ValueError, match="generation_batch_size of at least 2"):
        _halo_grpo_config(tmp_path, num_generations=1, per_device_train_batch_size=1, gradient_accumulation_steps=1)


def test_halo_grpo_config_preserves_trl_validation_for_other_values(tmp_path):
    with pytest.raises(ValueError, match="cannot|can not|both"):
        _halo_grpo_config(tmp_path, num_generations=1, generation_batch_size=4, steps_per_generation=2)
    with pytest.raises(ValueError, match="at least 2"):
        _halo_grpo_config(tmp_path, num_generations=-1, gradient_accumulation_steps=4)
    cfg = _halo_grpo_config(tmp_path, num_generations=4, per_device_train_batch_size=1, gradient_accumulation_steps=4)
    assert cfg.num_generations == 4
    assert cfg.generation_batch_size == 4


# ---------------------------------------------------------------------------
# 2. Batch-centered advantages (exact parity with SimplePT centered_advantages)
# ---------------------------------------------------------------------------


def test_batch_centered_advantages_exact_parity_and_invalid_mask():
    rewards = torch.tensor([1.0, 0.0, 1.0, 0.0, 999.0], dtype=torch.float32)
    valid = torch.tensor([True, True, True, True, False])
    adv = batch_centered_advantages(rewards, "none", valid_mask=valid)
    expected = torch.tensor([0.5, -0.5, 0.5, -0.5, 0.0], dtype=torch.float32)
    torch.testing.assert_close(adv, expected, atol=0.0, rtol=0.0)


def test_batch_centered_advantages_all_equal_and_all_invalid():
    adv_tied = batch_centered_advantages(torch.tensor([1.0, 1.0, 1.0]), "none")
    torch.testing.assert_close(adv_tied, torch.zeros(3))

    adv_invalid = batch_centered_advantages(torch.tensor([1.0, 0.0]), "none", valid_mask=torch.tensor([False, False]))
    torch.testing.assert_close(adv_invalid, torch.zeros(2))


def test_batch_centered_advantages_batch_scaling_with_std_floor():
    rewards = torch.tensor([1.0, 0.0, 0.0, 0.0], dtype=torch.float32)
    raw = rewards - rewards.double().mean()
    std = raw.std(unbiased=True).clamp(min=0.0)
    adv = batch_centered_advantages(rewards, "batch", std_floor=0.0)
    torch.testing.assert_close(adv, (raw / (std + 1e-4)).float(), atol=1e-6, rtol=1e-6)

    # Large std floor dominates
    adv_floored = batch_centered_advantages(rewards, "batch", std_floor=10.0)
    torch.testing.assert_close(adv_floored, (raw / (10.0 + 1e-4)).float(), atol=1e-6, rtol=1e-6)


def test_batch_centered_advantages_refuses_group_scaling_and_nonfinite():
    with pytest.raises(ValueError, match="scale_rewards='group'"):
        batch_centered_advantages(torch.tensor([1.0, 0.0]), "group")
    with pytest.raises(ValueError, match="Non-finite"):
        batch_centered_advantages(torch.tensor([1.0, float("nan")]), "none")


# ---------------------------------------------------------------------------
# 3. Baseline & reasoning construction gates + script early-gate AST checks
# ---------------------------------------------------------------------------


def test_reject_invalid_advantage_baseline_gates(tmp_path):
    g1 = _halo_grpo_config(
        tmp_path,
        num_generations=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        scale_rewards="none",
    )
    # group baseline refuses num_generations=1
    with pytest.raises(ValueError, match="num_generations=1 requires advantage_baseline='batch'"):
        reject_invalid_advantage_baseline("group", g1, drop_degenerate_groups=False, use_maxrl=False)

    # batch baseline admits valid setup
    reject_invalid_advantage_baseline("batch", g1, drop_degenerate_groups=False, use_maxrl=False, dp_world_size=1)

    # batch baseline refuses group-only options
    g1_group_scale = _halo_grpo_config(
        tmp_path,
        num_generations=1,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        scale_rewards="group",
    )
    with pytest.raises(ValueError, match="scale_rewards='group'"):
        reject_invalid_advantage_baseline("batch", g1_group_scale, drop_degenerate_groups=False, use_maxrl=False)
    with pytest.raises(ValueError, match="drop_degenerate_groups=true"):
        reject_invalid_advantage_baseline("batch", g1, drop_degenerate_groups=True, use_maxrl=False)
    with pytest.raises(ValueError, match="use_maxrl=true"):
        reject_invalid_advantage_baseline("batch", g1, drop_degenerate_groups=False, use_maxrl=True)
    with pytest.raises(ValueError, match="use_rlrr=true"):
        reject_invalid_advantage_baseline("batch", g1, drop_degenerate_groups=False, use_maxrl=False, use_rlrr=True)

    # Fewer than 2 distinct DP rollouts under TP replication
    tiny_tp = SimpleNamespace(
        num_generations=1,
        scale_rewards="none",
        per_device_train_batch_size=1,
        steps_per_generation=1,
        gradient_accumulation_steps=1,
    )
    with pytest.raises(ValueError, match="at least 2 distinct rollouts"):
        reject_invalid_advantage_baseline(
            "batch", tiny_tp, drop_degenerate_groups=False, use_maxrl=False, dp_world_size=1
        )


def test_reject_batch_baseline_reasoning_terms():
    cfg = AsyncRolloutConfig(advantage_baseline="batch", drop_degenerate_groups=False)
    env_random = SimpleNamespace(reasoning_effort="random")
    with pytest.raises(ValueError, match="reasoning_effort='random'"):
        reject_batch_baseline_reasoning_terms(cfg, env_random, price_on=False)

    env_fixed = SimpleNamespace(reasoning_effort="medium")
    with pytest.raises(ValueError, match="reasoning_terms_in_failed_groups=false"):
        reject_batch_baseline_reasoning_terms(cfg, env_fixed, price_on=True)

    cfg_charged = AsyncRolloutConfig(
        advantage_baseline="batch", drop_degenerate_groups=False, reasoning_terms_in_failed_groups=True
    )
    reject_batch_baseline_reasoning_terms(cfg_charged, env_fixed, price_on=True)


@pytest.mark.parametrize("script_rel", ["scripts/training/grpo/environmental.py", "scripts/training/grpo/online.py"])
def test_grpo_scripts_use_halo_grpo_config_and_reject_baseline_before_model_load(script_rel):
    mod = load_script_module(script_rel, f"sr_script_{script_rel.replace('/', '_').replace('.', '_')}")
    src = textwrap.dedent(inspect.getsource(mod.main))
    tree = ast.parse(src)
    calls = [
        (node.lineno, getattr(node.func, "id", None))
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
    ]
    parse_call = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "parse_script_args"
    )
    parsed_names = [arg.id for arg in parse_call.args if isinstance(arg, ast.Name)]
    assert "HaloGRPOConfig" in parsed_names
    baseline_line = next(line for line, name in calls if name == "reject_invalid_advantage_baseline")
    load_line = next(line for line, name in calls if name == "load_model_and_tokenizer")
    assert baseline_line < load_line


# ---------------------------------------------------------------------------
# 4. FlashREINFORCE Bernoulli KL & Standalone Token MIS
# ---------------------------------------------------------------------------


def test_sampled_action_kl_matches_exact_bernoulli_kl():
    q_lp = torch.tensor([-0.1, -1.5, -5.0, -0.5, 0.0], dtype=torch.float64)
    p_lp = torch.tensor([-0.3, -1.2, -6.5, -0.5, -0.2], dtype=torch.float64)
    kl = sampled_action_kl(q_lp, p_lp)

    # Independent high-precision formula for Bernoulli(q) || Bernoulli(p), matching the -eps_fp32 ceiling clamp
    cap = -torch.finfo(torch.float32).eps
    q = torch.exp(q_lp.clamp(max=cap))
    p = torch.exp(p_lp.clamp(max=cap))
    ref = q * (torch.log(q) - torch.log(p)) + (1.0 - q) * (torch.log1p(-q) - torch.log1p(-p))
    torch.testing.assert_close(kl, ref, atol=1e-12, rtol=1e-12)
    assert (kl >= 0.0).all()
    # Identical log-probs => exact 0
    assert kl[3].item() == pytest.approx(0.0, abs=1e-12)


def test_apply_is_masks_standalone_token_mis_and_overflow_safety():
    # Tokens: inside band [0.5, 5.0], below 0.5, above 5.0, extreme overflow (+500), extreme underflow (-500)
    logps_diff = torch.tensor(
        [[0.0, math.log(2.0), math.log(0.25), math.log(8.0), 500.0, -500.0]], dtype=torch.float32
    )
    corrected = torch.ones_like(logps_diff, dtype=torch.bool)
    traj_ids = torch.tensor([0])
    # Starting ratio was TIS-clipped at 3.0; token MIS should restore raw ratio (2.0 <= 5.0) inside band and zero outside
    initial_ratio = torch.clamp(torch.exp(logps_diff.clamp(max=20.0)), max=3.0)
    cfg = ISRMaskConfig(mis_low=0.5, mis_high=5.0)

    out, stats = apply_is_masks(initial_ratio, logps_diff, corrected, traj_ids, cfg)
    assert torch.isfinite(out).all()
    expected = torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)
    torch.testing.assert_close(out, expected, atol=1e-5, rtol=1e-5)
    masked, total = stats[MIS_MASKED_FRAC_KEY]
    assert masked.item() == 4
    assert total.item() == 6


def test_apply_is_masks_bernoulli_kl_sequence_gate():
    # Trajectory 0: identical policy/behavior => KL = 0 -> kept
    # Trajectory 1: large shift => KL >> 0.003 -> whole trajectory rejected
    sampling_logps = torch.tensor([[-0.7, -0.7, -0.7], [-0.5, -0.5, -0.5]], dtype=torch.float32)
    policy_logps = torch.tensor([[-0.7, -0.7, -0.7], [-1.5, -1.5, -1.5]], dtype=torch.float32)
    logps_diff = policy_logps - sampling_logps
    corrected = torch.ones_like(sampling_logps, dtype=torch.bool)
    traj_ids = torch.tensor([0, 1])
    ratio = torch.ones_like(sampling_logps)
    cfg = ISRMaskConfig(bernoulli_kl_delta=0.003)

    traj_kl = traj_mean_bernoulli_kl(sampling_logps, policy_logps, corrected, traj_ids, 2)
    assert traj_kl[0].item() == pytest.approx(0.0, abs=1e-9)
    assert traj_kl[1].item() > 0.05

    out, stats = apply_is_masks(
        ratio, logps_diff, corrected, traj_ids, cfg, sampling_logps=sampling_logps, policy_logps=policy_logps
    )
    torch.testing.assert_close(out[0], torch.ones(3))
    torch.testing.assert_close(out[1], torch.zeros(3))
    rejected, total = stats[BERNOULLI_KL_REJECTED_FRAC_KEY]
    assert rejected.item() == 1
    assert total == 2


def test_isr_config_and_inert_stage_validations():
    with pytest.raises(ValueError, match="isr_mis_low and isr_mis_high must be set together"):
        ISRMaskConfig(mis_low=0.5)
    with pytest.raises(ValueError, match="score_centering_top_k"):
        AsyncRolloutConfig(
            rollout_backend="sglang",
            score_centering_top_k=16,
            isr_mis_low=0.5,
            isr_mis_high=5.0,
        )
    assert ISRMaskConfig(bernoulli_kl_delta=0.003).sums_sequence_logratio is True
    assert ISRMaskConfig(mis_low=0.5, mis_high=5.0).sums_sequence_logratio is False
    with pytest.raises(ValueError, match="isr_mis"):
        reject_inert_isr_stages(
            ISRMaskConfig(mis_low=0.5, mis_high=5.0), is_correction=False, skip_update_masked_frac=None
        )


# ---------------------------------------------------------------------------
# 5. Sampled score-centering estimator & MIS-SC metrics
# ---------------------------------------------------------------------------


def test_centered_logps_sampled_estimator_matches_simplept_formula():
    torch.manual_seed(7)
    vocab = 32
    theta = torch.randn(vocab, dtype=torch.float64, requires_grad=True)
    sampler_logits = theta.detach() + 0.3 * torch.randn(vocab, dtype=torch.float64)
    lp = torch.log_softmax(theta, dim=-1)
    q = torch.log_softmax(sampler_logits, dim=-1)

    y = torch.tensor([3, 7])
    cand_ids = torch.tensor([[1, 3, 5, -1], [0, 2, 4, 6]])
    cand_mask = cand_ids >= 0
    lp_cand = torch.where(cand_mask, lp[cand_ids.clamp(min=0)], -math.inf)
    q_cand = torch.where(cand_mask, q[cand_ids.clamp(min=0)], -math.inf)

    out, metrics = centered_logps(
        lp[y],
        lp_cand,
        q[y],
        q_cand,
        cand_mask,
        torch.ones(2, dtype=torch.bool),
        weights="mis",
        tis_clip=3.0,
        mis_low=0.5,
        mis_high=5.0,
        estimator="sampled",
    )

    # Exact SimplePT sampled score-centering formula:
    # w_y * lp_y - (1/K) * sum_{z in valid} w(z) * lp(z)
    def mis_w(log_r):
        r = torch.exp(log_r.clamp(min=-20.0, max=20.0))
        return torch.where((r >= 0.5) & (r <= 5.0), r, torch.zeros_like(r))

    expected_terms = []
    for row in range(2):
        wy = mis_w(lp[y[row]].detach() - q[y[row]])
        valid_ids = cand_ids[row][cand_mask[row]]
        wz = mis_w(lp[valid_ids].detach() - q[valid_ids])
        term = wy * lp[y[row]] - (wz * lp[valid_ids]).sum() / len(valid_ids)
        expected_terms.append(term)
    expected = torch.stack(expected_terms)
    torch.testing.assert_close(out, expected, atol=1e-12, rtol=1e-12)
    (grad_actual,) = torch.autograd.grad(out.sum(), theta, retain_graph=True)
    (grad_expected,) = torch.autograd.grad(expected.sum(), theta)
    torch.testing.assert_close(grad_actual, grad_expected, atol=1e-12, rtol=1e-12)
    assert metrics.weight.shape == (2,)


def test_score_centering_mixin_records_ess_bernoulli_kl_and_logratio():
    class _Harness(ScoreCenteringMixin):
        def __init__(self):
            self._score_centering = ScoreCenteringConfig(top_k=2, weights="mis", mis_low=0.5, mis_high=5.0)
            self._centering_metrics = WorldMetrics()
            self.vllm_importance_sampling_clip_max = 3.0

    h = _Harness()
    lp_y = torch.tensor([[-0.5, -1.2]], dtype=torch.float32, requires_grad=True)
    lp_head = torch.tensor([[[-0.5, -1.0], [-1.2, -0.8]]], dtype=torch.float32, requires_grad=True)
    logps = torch.cat([lp_y.unsqueeze(-1), lp_head], dim=-1)
    batch = {
        IS_SAMPLING_LOGPS_KEY: torch.tensor([[-0.6, -1.1]], dtype=torch.float32),
        TOPK_IDS_KEY: torch.tensor([[[1, 2], [3, 4]]], dtype=torch.int32),
        TOPK_LOGPS_KEY: torch.tensor([[[-0.6, -1.1], [-1.1, -0.9]]], dtype=torch.float32),
        "completion_mask": torch.tensor([[1, 1]], dtype=torch.long),
    }
    h._center(batch, logps)
    logged = defaultdict(list)
    h._centering_metrics.flush(logged)
    for key in (
        "score_centering/weight_ess_frac",
        "score_centering/bernoulli_kl_mean",
        "score_centering/logratio_mean",
        "score_centering/weight_zero_frac",
    ):
        assert key in logged and len(logged[key]) == 1 and math.isfinite(logged[key][0])
    assert 0.0 < logged["score_centering/weight_ess_frac"][0] <= 1.0001
    assert logged["score_centering/bernoulli_kl_mean"][0] > 0.0


# ---------------------------------------------------------------------------
# 6. Online GRPO batch-centered baseline hook integration
# ---------------------------------------------------------------------------


def test_online_grpo_batch_centered_advantages_hook(tmp_path):
    class _FakeOnline(DistributedOnlineGRPOTrainer):
        def __init__(self):
            self.args = _halo_grpo_config(
                tmp_path,
                num_generations=1,
                per_device_train_batch_size=1,
                gradient_accumulation_steps=4,
                scale_rewards="none",
            )
            self.model = SimpleNamespace(training=True)
            self.scale_rewards = "none"
            self.reward_weights = torch.tensor([1.0], dtype=torch.float32)
            self._advantage_baseline = "batch"
            self._scale_rewards_std_floor = 0.0
            self._last_rewards_per_func = torch.tensor([[1.0], [0.0], [1.0], [0.0]], dtype=torch.float32)
            self._logs = {"advantages": [0.0, 0.0, 0.0, 0.0]}
            self._metrics = {"train": defaultdict(list), "eval": defaultdict(list)}
            self.accelerator = SimpleNamespace(
                process_index=0,
                device=torch.device("cpu"),
                gather=lambda t: t,
            )

    trainer = _FakeOnline()
    result = {"advantages": torch.zeros(4, dtype=torch.float32)}
    trainer._apply_batch_centered_advantages(result)
    torch.testing.assert_close(result["advantages"], torch.tensor([0.5, -0.5, 0.5, -0.5]))
    assert trainer._logs["advantages"] == [0.5, -0.5, 0.5, -0.5]
    assert trainer._metrics["train"][ZERO_ADVANTAGE_FRAC_KEY] == [0.0]


# ---------------------------------------------------------------------------
# 7. HTTP-only launch-base adapter sync (rollout_adapter_skip_base_push)
# ---------------------------------------------------------------------------


def test_rollout_adapter_skip_base_push_config_validation():
    with pytest.raises(ValueError, match="rollout_adapter_skip_base_push requires rollout_adapter_sync"):
        AsyncRolloutConfig(rollout_adapter_sync=False, rollout_adapter_skip_base_push=True)
    cfg = AsyncRolloutConfig(
        rollout_backend="sglang",
        rollout_adapter_sync=True,
        rollout_adapter_skip_base_push=True,
    )
    assert cfg.rollout_adapter_skip_base_push is True


def test_rollout_adapter_skip_base_push_skips_base_and_nccl_pool():
    model = _tiny_peft_qwen3()
    assert pushes_base(model, adapter_sync=True, skip_base_push=False) is True
    assert pushes_base(model, adapter_sync=True, skip_base_push=True) is False
    assert pushes_base(model, adapter_sync=False, skip_base_push=True) is True

    fake = FakeSGLangServer()
    fake.lora = {
        "max_lora_rank": 16,
        "lora_target_modules": ["q_proj", "v_proj"],
        "max_loaded_loras": 8,
        "max_loras_per_batch": 3,
    }
    launch_base = ServedBase(model_id="org/policy", path="/models/policy", revision=None)
    fake.served_model_name = launch_base.model_id
    fake.model_path = launch_base.path

    servers = AdapterServers([fake.url], client_cls=SGLangWeightSyncClient, connection_timeout=5.0)
    try:
        versions = AdapterVersions()
        routes = AdapterRoutes(SGLangWeightSyncClient.is_adapter_missing)
        sync = AdapterSync(
            resolve_adapter_serving(model),
            versions,
            routes,
            launch_base=launch_base,
            base_refusal=None,
            skip_base_push=True,
        )
        sync.servers = servers

        # Sync with pool=None succeeds cleanly without pushing base or touching any NCCL group
        trainer = SimpleNamespace(model=model)
        sync.sync(trainer, pool=None)
        assert versions.current is not None
        assert versions.current in fake.adapters

        # Mismatched server base is refused loudly naming rollout_adapter_skip_base_push
        fake.model_path = "/models/other-policy"
        with pytest.raises(RuntimeError, match="rollout_adapter_skip_base_push"):
            sync.sync(trainer, pool=None)
    finally:
        servers.close()
        fake.close()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
