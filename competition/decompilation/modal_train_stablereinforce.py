"""Launch Option A Online StableReinforce for Muse-Glimmer-30B on Modal (HTTP-only BF16 SGLang + LoRA adapter sync).

Architecture (zero NCCL across containers, zero public adapter-load exposure):
  - 1 or 2 pinned BF16 SGLang server containers (``public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0``,
    ``max_containers=1`` each, ``@modal.web_server(30000, requires_proxy_auth=True)``) serving the exact local HF
    snapshot of ``meta-models/Muse-Glimmer-30B`` with ``--enable-lora`` and Halo's flat top-k logprobs patch.
  - 1 Blackwell trainer container (``public.ecr.aws/whitecircle/halo:blackwell-1.3.0``) running a localhost
    ``ModalAuthReverseProxy`` sidecar on ``127.0.0.1:30000`` (and ``30001`` for 2 servers) that injects
    ``Modal-Key`` / ``Modal-Secret`` headers and follows Modal's >150s 303 redirect chains transparently.
  - Halo runs ``rollout_adapter_sync: true`` + ``rollout_adapter_skip_base_push: true``: every weight sync is pure
    HTTP ``/load_lora_adapter_from_tensors`` with zero generation pause and zero NCCL weight-sync communicator.

Prerequisite (one-time, creates edge-authenticated Proxy Auth credentials for the SGLang web server):
    1. Create a Proxy Auth Token in the Modal dashboard (Settings -> Proxy Auth Tokens).
    2. Store it in a Modal Secret named ``modal-proxy-auth``:
         modal secret create modal-proxy-auth MODAL_PROXY_KEY=<wk-...> MODAL_PROXY_SECRET=<ws-...>

Smoke test (2 steps, 1x B200 SGLang + 1x B200 Trainer):
    MODAL_IMAGE_BUILDER_VERSION=2025.06 modal run competition/decompilation/modal_train_stablereinforce.py \
      --run-name sr-smoke --max-steps 2
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import urlopen

import modal

CHECKOUT_ROOT = "/opt/halo-checkout"
REPO_ROOT = Path(__file__).resolve().parents[2] if modal.is_local() else Path(CHECKOUT_ROOT)
VOLUME_NAME = os.environ.get("MODAL_HALO_VOLUME", "halo-decompilation-runs")
TRAIN_GPU_SPEC = os.environ.get("MODAL_TRAIN_GPU", "B200")
SGLANG_GPU_SPEC = os.environ.get("MODAL_SGLANG_GPU", "B200")
TRAIN_IMAGE_TAG = os.environ.get("MODAL_HALO_IMAGE", "public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
SGLANG_IMAGE_TAG = os.environ.get("MODAL_SGLANG_IMAGE", "public.ecr.aws/whitecircle/halo:sglang-0.5.22-1.3.0")
PROXY_AUTH_SECRET_NAME = os.environ.get("MODAL_PROXY_AUTH_SECRET", "modal-proxy-auth")
BASE_MODEL = "meta-models/Muse-Glimmer-30B"
BASE_REVISION = "1297fd7dfeac4598948a5d15886968435c81c2b7"
SGLANG_PORT = 30000
SGLANG_CHAT_TEMPLATE_LOCAL = REPO_ROOT / "jinja-templates/muse-glimmer/muse-glimmer-reasoning-effort.jinja"
SGLANG_CHAT_TEMPLATE_REMOTE = "/opt/halo-templates/muse-glimmer-reasoning-effort.jinja"
DEFAULT_RECIPE = "competition/decompilation/muse-glimmer-30b-decompilation-stablereinforce.yaml"
DEFAULT_INIT_ADAPTER = "/mnt/halo/checkpoints/muse-glimmer-30b-decompilation-offline-grpo-grpo1-r16-k4/checkpoint-36"
IGNORE_PATTERNS = ["**/__pycache__/**", "**/*.pyc", "**/.pytest_cache/**", "**/.ruff_cache/**"]


def _gpu_count(gpu_spec: str) -> int:
    return 1 if ":" not in gpu_spec else int(gpu_spec.rsplit(":", 1)[1])


def _trainer_secrets() -> list[modal.Secret]:
    secrets = [
        modal.Secret.from_name(os.environ.get("MODAL_HF_SECRET", "huggingface-secret")),
        modal.Secret.from_name(PROXY_AUTH_SECRET_NAME),
    ]
    wandb_secret = os.environ.get("MODAL_WANDB_SECRET", "")
    if wandb_secret:
        secrets.append(modal.Secret.from_name(wandb_secret))
    return secrets


def _server_secrets() -> list[modal.Secret]:
    return [modal.Secret.from_name(os.environ.get("MODAL_HF_SECRET", "huggingface-secret"))]


app = modal.App("halo-muse-glimmer-decompilation-stablereinforce")
volume = modal.Volume.from_name(VOLUME_NAME, create_if_missing=True, version=2)

# Keep identical base layers to modal_train_sft.py / modal_train_offline_grpo.py so Modal reuses the Blackwell cache.
trainer_image = (
    modal.Image.from_registry(TRAIN_IMAGE_TAG)
    .entrypoint([])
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

sglang_image = (
    modal.Image.from_registry(SGLANG_IMAGE_TAG)
    .entrypoint([])
    .run_commands(
        'command -v python >/dev/null 2>&1 || ln -s "$(command -v python3)" /usr/local/bin/python',
        f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'",
    )
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "TMPDIR": "/mnt/halo/tmp",
        }
    )
    .add_local_file(SGLANG_CHAT_TEMPLATE_LOCAL, SGLANG_CHAT_TEMPLATE_REMOTE)
)

with trainer_image.imports():
    import yaml


def _launch_sglang_server() -> None:
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    for subdir in ("hf", "tmp"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    snapshot_dir = snapshot_download(BASE_MODEL, revision=BASE_REVISION)
    tp_size = _gpu_count(SGLANG_GPU_SPEC)
    command = [
        "python3",
        "-m",
        "sglang.launch_server",
        "--model-path",
        snapshot_dir,
        "--served-model-name",
        BASE_MODEL,
        "--host",
        "0.0.0.0",
        "--port",
        str(SGLANG_PORT),
        "--tp-size",
        str(tp_size),
        "--dtype",
        "bfloat16",
        "--language-model-only",
        "--context-length",
        "32768",
        "--mem-fraction-static",
        "0.88",
        "--chat-template",
        SGLANG_CHAT_TEMPLATE_REMOTE,
        "--reasoning-parser",
        "muse",
        "--tool-call-parser",
        "muse",
        "--enable-lora",
        "--max-lora-rank",
        "16",
        "--lora-target-modules",
        "q_proj",
        "k_proj",
        "v_proj",
        "o_proj",
        "gate_proj",
        "up_proj",
        "down_proj",
        "--max-loaded-loras",
        "4",
        "--max-loras-per-batch",
        "2",
    ]
    sys.stdout.write(f"Launching SGLang: {' '.join(command)}\n")
    sys.stdout.flush()
    subprocess.Popen(command)


@app.function(
    image=sglang_image,
    gpu=SGLANG_GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=_server_secrets(),
    max_containers=1,
    scaledown_window=900,
    timeout=10 * 3600,
)
@modal.concurrent(max_inputs=128)
@modal.web_server(SGLANG_PORT, startup_timeout=600.0, requires_proxy_auth=True)
def sglang_server_0() -> None:
    _launch_sglang_server()


@app.function(
    image=sglang_image,
    gpu=SGLANG_GPU_SPEC,
    volumes={"/mnt/halo": volume},
    secrets=_server_secrets(),
    max_containers=1,
    scaledown_window=900,
    timeout=10 * 3600,
)
@modal.concurrent(max_inputs=128)
@modal.web_server(SGLANG_PORT, startup_timeout=600.0, requires_proxy_auth=True)
def sglang_server_1() -> None:
    _launch_sglang_server()


def _verify_checkout_import() -> None:
    sys.path.insert(0, CHECKOUT_ROOT)
    import halo  # noqa: PLC0415
    from halo.configs.grpo import HaloGRPOConfig  # noqa: PLC0415

    resolved = Path(halo.__file__).resolve()
    if not resolved.is_relative_to(Path(CHECKOUT_ROOT)):
        raise RuntimeError(f"Expected halo from {CHECKOUT_ROOT}, got {resolved}")
    if HaloGRPOConfig is None:
        raise RuntimeError("Mounted Halo checkout is missing HaloGRPOConfig")


def _wait_for_proxy_health(local_urls: list[str], timeout_s: float = 660.0) -> None:
    deadline = time.monotonic() + timeout_s
    pending = set(local_urls)
    while pending and time.monotonic() < deadline:
        for url in list(pending):
            try:
                with urlopen(f"{url}/health", timeout=15) as resp:
                    if resp.status == 200:
                        sys.stdout.write(f"Rollout server ready via {url}\n")
                        sys.stdout.flush()
                        pending.remove(url)
            except (URLError, OSError):
                pass
        if pending:
            time.sleep(5.0)
    if pending:
        raise TimeoutError(f"SGLang server(s) {sorted(pending)} did not report healthy within {timeout_s:.0f}s")


def _write_effective_config(
    recipe_path: Path,
    local_urls: list[str],
    dataset: str,
    destination: Path,
) -> Path:
    config = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    if dataset:
        config["dataset"] = [dataset]
    if len(local_urls) == 1:
        config["rollout_server_url"] = local_urls[0]
        config.pop("rollout_server_configs", None)
    else:
        config.pop("rollout_server_url", None)
        config["rollout_server_configs"] = [{"url": url} for url in local_urls]
    destination.write_text(yaml.safe_dump(config, sort_keys=False), encoding="utf-8")
    return destination


@app.function(
    image=trainer_image,
    gpu=TRAIN_GPU_SPEC,
    cpu=16,
    volumes={"/mnt/halo": volume},
    secrets=_trainer_secrets(),
    timeout=10 * 3600,
)
def train_stablereinforce(
    upstream_urls: list[str],
    run_name: str = "sr-r16",
    recipe: str = DEFAULT_RECIPE,
    dataset: str = "",
    init_adapter: str = DEFAULT_INIT_ADAPTER,
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    gradient_accumulation_steps: int = 0,
    seed: int = -1,
    overwrite_output_dir: bool = False,
) -> int:
    _verify_checkout_import()
    from competition.decompilation.modal_proxy import ModalAuthReverseProxy  # noqa: PLC0415

    modal_key = os.environ.get("MODAL_PROXY_KEY", "")
    modal_secret = os.environ.get("MODAL_PROXY_SECRET", "")
    if not modal_key or not modal_secret:
        raise RuntimeError(
            f"Missing MODAL_PROXY_KEY / MODAL_PROXY_SECRET from Modal secret {PROXY_AUTH_SECRET_NAME!r}. "
            f"Create it with: modal secret create {PROXY_AUTH_SECRET_NAME} "
            "MODAL_PROXY_KEY=<wk-...> MODAL_PROXY_SECRET=<ws-...>"
        )

    for subdir in ("hf", "hf/datasets", "tmp", "checkpoints", "datasets", "logs"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    proxies: list[ModalAuthReverseProxy] = []
    local_urls: list[str] = []
    for idx, upstream in enumerate(upstream_urls):
        proxy = ModalAuthReverseProxy(
            upstream,
            modal_key=modal_key,
            modal_secret=modal_secret,
            listen_port=SGLANG_PORT + idx,
            request_timeout_s=900.0,
        )
        proxy.start()
        proxies.append(proxy)
        local_urls.append(proxy.local_url)

    output_dir = Path("/mnt/halo/checkpoints") / f"muse-glimmer-30b-decompilation-stablereinforce-{run_name}"
    log_dir = Path("/mnt/halo/logs") / f"muse-glimmer-30b-decompilation-stablereinforce-{run_name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    recipe_path = Path(CHECKOUT_ROOT) / recipe
    effective_config = _write_effective_config(recipe_path, local_urls, dataset, log_dir / "effective-config.yaml")

    nproc = _gpu_count(TRAIN_GPU_SPEC)
    launcher = ["python"] if nproc == 1 else ["torchrun", f"--nproc_per_node={nproc}"]
    command = [
        *launcher,
        "competition/decompilation/train_stablereinforce.py",
        str(effective_config),
        f"--output_dir={output_dir}",
    ]
    if init_adapter:
        if not Path(init_adapter).is_dir():
            raise FileNotFoundError(
                f"Warm-start adapter checkpoint {init_adapter!r} not found on Modal volume {VOLUME_NAME!r}. "
                "Pass --init-adapter '' to train from scratch on base Muse-Glimmer-30B."
            )
        command.append(f"--init_adapter={init_adapter}")
    if max_steps > 0:
        command.append(f"--max_steps={max_steps}")
    if num_train_epochs > 0:
        command.append(f"--num_train_epochs={num_train_epochs}")
    if learning_rate > 0:
        command.append(f"--learning_rate={learning_rate}")
    if gradient_accumulation_steps > 0:
        command.append(f"--gradient_accumulation_steps={gradient_accumulation_steps}")
    if seed >= 0:
        command.append(f"--seed={seed}")
    if overwrite_output_dir:
        command.append("--overwrite_output_dir=true")

    # Keep Ray Unix sockets and GCC grading tempdirs on fast local /tmp (not FUSE /mnt/halo/tmp).
    env = {**os.environ, "PYTHONPATH": CHECKOUT_ROOT, "TMPDIR": "/tmp"}
    log_path = log_dir / "modal-train.log"
    try:
        subprocess.run(["nvidia-smi"], check=False)
        _wait_for_proxy_health(local_urls)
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
        for proxy in proxies:
            proxy.stop()
        volume.commit()


@app.local_entrypoint()
def main(
    run_name: str = "sr-r16",
    recipe: str = DEFAULT_RECIPE,
    dataset: str = "",
    init_adapter: str = DEFAULT_INIT_ADAPTER,
    num_servers: int = 1,
    max_steps: int = -1,
    num_train_epochs: float = 0.0,
    learning_rate: float = 0.0,
    gradient_accumulation_steps: int = 0,
    seed: int = -1,
    overwrite_output_dir: bool = False,
) -> None:
    if num_servers not in (1, 2):
        raise ValueError(f"num_servers must be 1 or 2, got {num_servers}")
    urls = [sglang_server_0.get_web_url()]
    if num_servers == 2:
        urls.append(sglang_server_1.get_web_url())
    if any(not url for url in urls):
        raise RuntimeError(f"Failed to resolve Modal SGLang web server URL(s): {urls}")
    rc = train_stablereinforce.remote(
        upstream_urls=urls,
        run_name=run_name,
        recipe=recipe,
        dataset=dataset,
        init_adapter=init_adapter,
        max_steps=max_steps,
        num_train_epochs=num_train_epochs,
        learning_rate=learning_rate,
        gradient_accumulation_steps=gradient_accumulation_steps,
        seed=seed,
        overwrite_output_dir=overwrite_output_dir,
    )
    if rc != 0:
        raise SystemExit(rc)
