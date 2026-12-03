#!/usr/bin/env python
"""Run the LFM3 recipe through Halo on a tiny copy of its pinned text decoder, then reload the trained checkpoint."""

import math
from pathlib import Path

import torch
import yaml
from datasets import Dataset, DatasetDict
from huggingface_hub import snapshot_download
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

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
        "lfm3_precision": "compact-fp8",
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
    return {
        "checks": {
            "trained_with_compact_precision": "Installed LFM3 learner precision mode compact-fp8" in precision.stdout,
            "applied_release_liger": "Liger Kernel applied to remote modeling module" in launch.stdout,
            "all_steps_finite": all(math.isfinite(step["loss"]) for step in steps),
            "loss_fell_on_repeated_row": len(steps) == 3 and 0 < steps[-1]["loss"] < steps[0]["loss"],
            "release_convolution_exported": (checkpoint / "lfm3_conv.py").is_file(),
            "export_loaded_every_weight": not loading_problems(info),
            "trained_convolution_reloaded": not torch.equal(initial_conv, trained.model.layers[0].conv.conv.weight),
        }
    }


if __name__ == "__main__":
    run()
