"""Launch Muse-Glimmer-30B LoRA SFT on Modal using this checkout's Halo tree.

Halo 1.3.0 inside ``public.ecr.aws/whitecircle/halo:blackwell-1.3.0`` predates Muse Glimmer support,
so this launcher mounts the local ``competition``-branch checkout at ``/opt/halo-checkout`` and puts
it first on ``PYTHONPATH``.

Setup (once):
    uv tool install modal && modal setup
    modal secret create huggingface-secret HF_TOKEN=hf_...
    modal volume create --version=2 halo-decompilation-runs
    modal volume put halo-decompilation-runs \
      /path/to/gcc-decompilation-glm54-sft-v1 /datasets/gcc-decompilation-glm54-sft-v1

Smoke run (2 steps) and full run (3 epochs) on 1x B200 (default, lowest total cost):
    modal run competition/decompilation/modal_train_sft.py --max-steps 2 --run-name smoke
    modal run competition/decompilation/modal_train_sft.py --run-name run1

Optional 2x B200 CP=2 scale-out:
    MODAL_GPU=B200:2 modal run competition/decompilation/modal_train_sft.py \
      --context-parallel-size 2 --run-name run1-cp2
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import modal

CHECKOUT_ROOT = "/opt/halo-checkout"
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(CHECKOUT_ROOT)
VOLUME_NAME = os.environ.get("MODAL_HALO_VOLUME", "halo-decompilation-runs")
GPU_SPEC = os.environ.get("MODAL_GPU", "B200")
IMAGE_TAG = os.environ.get("MODAL_HALO_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
DEFAULT_RECIPE = "competition/decompilation/muse-glimmer-30b-decompilation-lora.yaml"
IGNORE_PATTERNS = ["**/__pycache__/**", "**/*.pyc", "**/.pytest_cache/**", "**/.ruff_cache/**"]


def _gpu_count(gpu_spec: str) -> int:
    if ":" not in gpu_spec:
        return 1
    return int(gpu_spec.rsplit(":", 1)[1])


def _build_secrets() -> list[modal.Secret]:
    secrets = [modal.Secret.from_name(os.environ.get("MODAL_HF_SECRET", "huggingface-secret"))]
    wandb_secret = os.environ.get("MODAL_WANDB_SECRET", "")
    if wandb_secret:
        secrets.append(modal.Secret.from_name(wandb_secret))
    return secrets


app = modal.App("halo-muse-glimmer-decompilation-sft")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

image = (
    modal.Image.from_registry(IMAGE_TAG)
    .entrypoint([])
    # Remove Halo 1.3.0's editable hook and /workspace tree so neither cwd nor .pth can shadow CHECKOUT_ROOT.
    .run_commands(
        f"pip uninstall -y halo && rm -rf /workspace/halo /workspace/scripts /workspace/jinja-templates && mkdir -p {CHECKOUT_ROOT}"
    )
    .workdir(CHECKOUT_ROOT)
    .env(
        {
            "PYTHONPATH": CHECKOUT_ROOT,
            "CUDA_DEVICE_MAX_CONNECTIONS": "1",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "TMPDIR": "/mnt/halo/tmp",
            "HALO_DATA_ROOT": "/mnt/halo",
        }
    )
    .add_local_dir(REPO_ROOT / "halo", f"{CHECKOUT_ROOT}/halo", ignore=IGNORE_PATTERNS)
    .add_local_dir(REPO_ROOT / "scripts", f"{CHECKOUT_ROOT}/scripts", ignore=IGNORE_PATTERNS)
    .add_local_dir(REPO_ROOT / "jinja-templates", f"{CHECKOUT_ROOT}/jinja-templates", ignore=IGNORE_PATTERNS)
    .add_local_dir(
        REPO_ROOT / "competition" / "decompilation",
        f"{CHECKOUT_ROOT}/competition/decompilation",
        ignore=IGNORE_PATTERNS,
    )
)

with image.imports():
    import yaml


def _verify_checkout_import() -> None:
    sys.path.insert(0, CHECKOUT_ROOT)
    import halo  # noqa: PLC0415
    from halo.distributed.context_parallel.families import ULYSSES_ATTENTION_MAP  # noqa: PLC0415

    resolved = Path(halo.__file__).resolve()
    if not resolved.is_relative_to(Path(CHECKOUT_ROOT)):
        raise RuntimeError(f"Expected halo from {CHECKOUT_ROOT}, got {resolved}")
    if "MuseGlimmerTextAttention" not in ULYSSES_ATTENTION_MAP:
        raise RuntimeError("Mounted Halo checkout is missing MuseGlimmerTextAttention support")


def _write_effective_config(recipe_path: Path, dataset: str, destination: Path) -> Path:
    if not dataset:
        return recipe_path
    config = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    # Halo refuses --dataset on the CLI because dataset accepts a list; write a derived YAML instead.
    config["dataset"] = [dataset]
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return destination


def _verify_local_dataset(config_path: Path) -> None:
    config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    sources = config.get("dataset", [])
    if isinstance(sources, str):
        sources = [sources]
    for source in sources:
        if source.startswith("/") and not Path(source).exists():
            raise FileNotFoundError(
                f"Dataset path {source} is missing on the Modal Volume '{VOLUME_NAME}'. "
                f"Upload it first with: modal volume put {VOLUME_NAME} "
                f"<local-gcc-decompilation-glm54-sft-v1> /datasets/gcc-decompilation-glm54-sft-v1"
            )


@app.function(
    image=image,
    gpu=GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=_build_secrets(),
    timeout=6 * 3600,
)
def train_sft(
    run_name: str = "run1",
    recipe: str = DEFAULT_RECIPE,
    dataset: str = "",
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    gradient_accumulation_steps: int = 0,
    max_length: int = 0,
    context_parallel_size: int = 0,
    seed: int = -1,
    report_to: str = "",
    overwrite_output_dir: bool = False,
) -> int:
    _verify_checkout_import()
    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets", "logs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    output_dir = Path("/mnt/halo/checkpoints") / f"muse-glimmer-30b-decompilation-lora-{run_name}"
    log_dir = Path("/mnt/halo/logs") / f"muse-glimmer-30b-decompilation-lora-{run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = Path(CHECKOUT_ROOT) / recipe
    effective_config = _write_effective_config(recipe_path, dataset, log_dir / "effective-config.yaml")
    _verify_local_dataset(effective_config)

    nproc = _gpu_count(GPU_SPEC)
    launcher = ["python"] if nproc == 1 else ["torchrun", f"--nproc_per_node={nproc}"]
    command = [
        *launcher,
        "scripts/training/sft.py",
        str(effective_config),
        f"--output_dir={output_dir}",
    ]
    if max_steps > 0:
        command.append(f"--max_steps={max_steps}")
    if num_train_epochs > 0:
        command.append(f"--num_train_epochs={num_train_epochs}")
    if learning_rate > 0:
        command.append(f"--learning_rate={learning_rate}")
    if gradient_accumulation_steps > 0:
        command.append(f"--gradient_accumulation_steps={gradient_accumulation_steps}")
    if max_length > 0:
        command.append(f"--max_length={max_length}")
    if context_parallel_size > 1:
        command.append(f"--context_parallel_size={context_parallel_size}")
    if seed >= 0:
        command.append(f"--seed={seed}")
    if report_to:
        command.append(f"--report_to={report_to}")
    if overwrite_output_dir:
        command.append("--overwrite_output_dir=true")

    env = {**os.environ, "PYTHONPATH": CHECKOUT_ROOT}
    log_path = log_dir / "modal-train.log"
    try:
        subprocess.run(["nvidia-smi"], check=False)
        subprocess.run(["df", "-h", "/mnt/halo"], check=False)
        sys.stdout.write(f"Launching: {' '.join(command)}\n")
        sys.stdout.flush()
        with (
            log_path.open("a", encoding="utf-8") as log_file,
            subprocess.Popen(
                command,
                cwd=CHECKOUT_ROOT,
                env=env,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
            ) as proc,
        ):
            assert proc.stdout is not None
            for line in proc.stdout:
                sys.stdout.write(line)
                sys.stdout.flush()
                log_file.write(line)
            return proc.wait()
    finally:
        volume.commit()


@app.local_entrypoint()
def main(
    run_name: str = "run1",
    recipe: str = DEFAULT_RECIPE,
    dataset: str = "",
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    gradient_accumulation_steps: int = 0,
    max_length: int = 0,
    context_parallel_size: int = 0,
    seed: int = -1,
    report_to: str = "",
    overwrite_output_dir: bool = False,
) -> None:
    rc = train_sft.remote(
        run_name=run_name,
        recipe=recipe,
        dataset=dataset,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        max_length=max_length,
        context_parallel_size=context_parallel_size,
        seed=seed,
        report_to=report_to,
        overwrite_output_dir=overwrite_output_dir,
    )
    if rc != 0:
        raise SystemExit(rc)
