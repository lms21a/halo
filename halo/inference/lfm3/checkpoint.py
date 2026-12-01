"""Read the Hub's named safetensor shards without importing checkpoint code."""

import json
from pathlib import Path

from huggingface_hub import snapshot_download
from safetensors.torch import load_file


def model_directory(model, revision=None):
    path = Path(model).expanduser()
    if path.is_dir():
        return path
    return Path(
        snapshot_download(
            str(model),
            revision=revision,
            allow_patterns=["config.json", "model.safetensors", "model-*.safetensors", "model.safetensors.index.json"],
        )
    )


def checkpoint_tensors(directory):
    index = directory / "model.safetensors.index.json"
    if not index.is_file():
        return load_file(directory / "model.safetensors", device="cpu")
    weight_map = json.loads(index.read_text())["weight_map"]
    tensors = {}
    for filename in sorted(set(weight_map.values())):
        if Path(filename).name != filename or not filename.endswith(".safetensors"):
            raise ValueError(f"Invalid checkpoint shard {filename!r}")
        shard = load_file(directory / filename, device="cpu")
        assigned = {name for name, path in weight_map.items() if path == filename}
        if assigned != shard.keys():
            raise ValueError(f"Tensor keys in {filename!r} differ from the checkpoint index")
        tensors.update(shard)
    return tensors
