"""Find a model config on disk or by a Hugging Face repo id. Does not download weights."""

import json
from pathlib import Path
from urllib.request import urlopen

from .errors import UnsupportedDtype


def fetch_config(repo, timeout=30):
    """GET config.json for a public repo id. The caller decides whether to use the network."""
    url = f"https://huggingface.co/{repo}/resolve/main/config.json"
    with urlopen(url, timeout=timeout) as response:
        return json.loads(response.read().decode("utf-8"))


def resolve_config(spec, fetch=fetch_config):
    """Return (config, local_dir or None, kind) for a directory, config.json, or repo id."""
    path = Path(spec)
    if path.is_dir():
        file = path / "config.json"
        if not file.is_file():
            raise UnsupportedDtype(f"{path} has no config.json")
        return json.loads(file.read_text(encoding="utf-8")), path, "dir"
    if path.is_file() and path.suffix == ".json":
        return json.loads(path.read_text(encoding="utf-8")), path.parent, "dir"
    if path.is_file():
        raise UnsupportedDtype(f"{path} is a file; GGUF goes to the MPS backend and MLX needs a directory")
    if not spec or "\\" in str(spec):
        raise UnsupportedDtype(f"{spec} is not a model directory or a repo id")
    return fetch(str(spec)), None, "repo"


def safetensor_bytes(directory):
    """Bytes of model*.safetensors, skipping circuit and leanify shards that are not the language weights."""
    if directory is None or not Path(directory).is_dir():
        return 0
    total = 0
    for file in Path(directory).iterdir():
        name = file.name
        if not file.is_file() or not name.endswith(".safetensors"):
            continue
        if "circuit" in name or "leanify" in name:
            continue
        if name.startswith("model"):
            total += file.stat().st_size
    return total
