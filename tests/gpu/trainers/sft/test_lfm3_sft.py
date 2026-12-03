#!/usr/bin/env python
"""Run the LFM3 recipe through Halo on a tiny copy of its pinned text decoder, then reload the trained checkpoint."""

import math
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from halo.kernels.lfm3.attention_checkpoint import install_attention_checkpoint
from halo.kernels.lfm3.short_conv import install_short_conv
from halo.model_loading.liger.cross_entropy import warm_lfm3_head_loss
from halo.model_loading.liger.family_specs import LIGER_FAMILY_SPECS
from halo.model_loading.liger.fused_modules import apply_fused_modules_to_model
from tests.common.checkpoint_io import loading_problems
from tests.common.entry_scripts import checkpoint_dir, launch_command, logged_steps, run_launch
from tests.common.harness import gpu_test_main
from tests.common.repo import REPO_ROOT

RECIPE = REPO_ROOT / "examples/sft/lfm3/lfm3-1.7b-ultrachat.yaml"


def _build_tiny_checkpoint(recipe: dict, target: Path) -> torch.Tensor:
    snapshot = snapshot_download(
        recipe["model_name_or_path"],
        revision=recipe["model_revision"],
        allow_patterns=["*.json", "*.py", "*.jinja", "*.model"],
    )
    config = AutoConfig.from_pretrained(snapshot, trust_remote_code=recipe["trust_remote_code"])
    config.update(
        {
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 32,
            "num_hidden_layers": 3,
            "layer_types": ["conv", "full_attention", "sliding_attention"],
            "sliding_window": 16,
        }
    )
    model = AutoModelForCausalLM.from_config(config, trust_remote_code=recipe["trust_remote_code"]).bfloat16()
    model.save_pretrained(target)
    AutoTokenizer.from_pretrained(snapshot).save_pretrained(target)
    return model.model.layers[0].conv.conv.weight.detach().clone()


def _check_fused_loss(model):
    model = model.to(device="cuda", dtype=torch.bfloat16)
    ids = torch.arange(1, 33, device="cuda").view(1, -1)
    labels = ids.clone()
    labels[:, ::5] = -100
    weight = model.lm_head.weight
    # The trainer can normalize over multiple microbatches.
    count = 2 * labels[:, 1:].ne(-100).sum()
    model.train()
    original = model(ids, labels=labels, num_items_in_batch=count, use_cache=False)
    (expected_grad,) = torch.autograd.grad(original.loss, weight)
    model.eval()
    with torch.no_grad():
        (expected_logits,) = model(ids, return_dict=False, logits_to_keep=2, use_cache=False)
    spec = next(item for item in LIGER_FAMILY_SPECS if "lfm3" in item.model_types)
    apply_fused_modules_to_model(model, spec, {"fused_linear_cross_entropy": True})
    warm_lfm3_head_loss(model)
    assert all(p.grad is None for p in model.parameters())
    with torch.no_grad():
        (actual_logits,) = model(ids, return_dict=False, logits_to_keep=2, use_cache=False)
    torch.testing.assert_close(actual_logits, expected_logits, rtol=0, atol=0)
    model.train()
    scored = model(ids, labels=labels, num_items_in_batch=count, use_cache=False, return_token_accuracy=True)
    assert scored.logits is None and scored.token_accuracy is not None
    torch.testing.assert_close(scored.loss.float(), original.loss.float(), rtol=0.005, atol=1e-5)
    (grad,) = torch.autograd.grad(scored.loss, weight)
    assert (grad.float() - expected_grad.float()).norm() <= 0.03 * expected_grad.float().norm()


def _check_packed_conv(model):
    model = model.cuda().bfloat16().train()
    conv = model.model.layers[0].conv
    # Rows reuse document IDs. The split at token 16 also crosses a Triton tile.
    docs = torch.tensor([[0] * 16 + [1] * 3, [1] * 2 + [2] * 17], dtype=torch.int32, device="cuda")
    x = conv.conv.weight.new_empty((2, 19, model.config.hidden_size)).normal_().requires_grad_()
    params = (x, *conv.parameters())
    reference = conv(x, seq_idx=docs)
    upstream = torch.randn_like(reference)
    expected = torch.autograd.grad(reference, params, upstream)
    install_short_conv(model, 38, checkpoint_layers=1)
    projections = []
    with conv.in_proj.register_forward_pre_hook(lambda module, args: projections.append(args[0].shape)):
        output = conv(x, seq_idx=docs)
        grads = torch.autograd.grad(output, params, upstream, retain_graph=True)
    assert projections == [x.shape, x.shape]
    for actual, ref in zip((output, *grads), (reference, *expected), strict=True):
        assert (actual.float() - ref.float()).norm() <= 0.02 * ref.float().norm()
    # A loss on the first two tokens of row 2 cannot reach the preceding row or its next document.
    (dx,) = torch.autograd.grad(output[1, :2].sum(), x)
    assert dx[1, :2].any() and not dx[0].any() and not dx[1, 2:].any()
    # A loss within row 1's second document cannot send gradients into its first one.
    (dx,) = torch.autograd.grad(conv(x, seq_idx=docs)[0, 16:].sum(), x)
    assert dx[0, 16:].any() and not dx[0, :16].any() and not dx[1].any()


def _check_attention_checkpoint(model):
    model = model.cuda().bfloat16().train()
    ids = torch.arange(1, 39, device="cuda").reshape(2, 19)
    params = tuple(model.parameters())

    def evaluate():
        loss = model(ids, labels=ids, use_cache=False).loss
        return (loss, *torch.autograd.grad(loss, params))

    expected = evaluate()
    install_attention_checkpoint(model)
    for actual, ref in zip(evaluate(), expected, strict=True):
        torch.testing.assert_close(actual, ref, rtol=0, atol=0)


@gpu_test_main(exact_world_size=1, prefix="lfm3_sft", partial_state=False, process_group=False)
def run(ctx):
    torch.manual_seed(42)
    scratch = Path(ctx.output_dir)
    recipe = yaml.safe_load(RECIPE.read_text())
    initial_conv = _build_tiny_checkpoint(recipe, scratch / "model")
    conversation = [
        {"role": "user", "content": "What is two plus two?"},
        {"role": "assistant", "content": "Two plus two equals four."},
    ]
    rows = Dataset.from_dict({recipe["conversation_field"]: [conversation] * 32})
    DatasetDict({"train": rows, "test": rows.select([0])}).save_to_disk(str(scratch / "data"))
    output = scratch / "output"
    recipe.update(
        model_name_or_path=str(scratch / "model"),
        dataset=str(scratch / "data"),
        output_dir=str(output),
        max_length=128,
        max_steps=3,
        per_device_train_batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-3,
        lr_scheduler_type="constant",
        warmup_steps=0,
        save_strategy="steps",
        save_steps=3,
        eval_strategy="no",
        logging_steps=1,
        report_to="none",
    )
    config_path = scratch / "run.yaml"
    config_path.write_text(yaml.safe_dump(recipe))
    launch = run_launch(launch_command("sft", config_path, nproc=1, port=None, overrides=[]))
    launch.check_returncode()

    # Wrapped text gives the precision warmup a fixed token count and exercises the SFT argument.
    precision_recipe = {
        **recipe,
        "packing": True,
        "packing_strategy": "wrapped",
        "eval_packing": False,
        "train_on_completions_only": False,
        "optim": "offloaded_adamw",
        "lfm3_gated_conv": True,
        "lfm3_checkpoint_attention": True,
        "lfm3_precision": "compact-fp8",
        "lfm3_loss_chunk_multiplier": 8,
        "lfm3_fused_gate_up": True,
        "lfm3_checkpoint_conv_layers": 1,
        "lfm3_retain_mlp_layers": 1,
        "liger_kernel_config": {**recipe["liger_kernel_config"], "fused_linear_cross_entropy": True},
        "gradient_accumulation_steps": 1,
        "max_steps": 2,
        "save_strategy": "no",
        "output_dir": str(scratch / "precision-output"),
        "train_sampling_strategy": "sequential",
    }
    precision_recipe.pop("assistant_message_template")
    precision_path = scratch / "precision.yaml"
    precision_path.write_text(yaml.safe_dump(precision_recipe))
    precision = run_launch(launch_command("sft", precision_path, nproc=1, port=None, overrides=[]))
    precision.check_returncode()

    checkpoint = checkpoint_dir(output, 3)
    steps = logged_steps(checkpoint)
    trained, info = AutoModelForCausalLM.from_pretrained(
        checkpoint, local_files_only=True, trust_remote_code=True, output_loading_info=True
    )
    convolution_updated = not torch.equal(initial_conv, trained.model.layers[0].conv.conv.weight)
    _check_fused_loss(trained)
    _check_packed_conv(trained)
    _check_attention_checkpoint(trained)
    return {
        "checks": {
            "fused_loss_mask_normalizer_and_grad": True,
            "trained_with_compact_precision": "Installed LFM3 learner precision mode compact-fp8" in precision.stdout,
            "applied_release_liger": "Liger Kernel applied to remote modeling module" in launch.stdout,
            "all_steps_finite": all(math.isfinite(step["loss"]) for step in steps),
            "loss_fell_on_repeated_row": len(steps) == 3 and 0 < steps[-1]["loss"] < steps[0]["loss"],
            "release_convolution_exported": (checkpoint / "lfm3_conv.py").is_file(),
            "export_loaded_every_weight": not loading_problems(info),
            "trained_convolution_reloaded": convolution_updated,
        }
    }


if __name__ == "__main__":
    run()
