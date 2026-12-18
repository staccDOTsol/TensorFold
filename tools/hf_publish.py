"""Publish manifest entries to the staccs namespace. Quantized GGUF and lecore VQ only.

HF_TOKEN is read from the environment. An unset token prints a notice and exits 0.
A safetensors, bf16, fp16, or fp32 file rejects the whole batch before any upload.
"""

from __future__ import annotations

import os
import re
import sys
from pathlib import Path

import yaml

NAMESPACE = "staccs"
_FULL = re.compile(r"(?i)(?:^|[^a-z0-9])(?:bf16|fp16|fp32|f16|f32)(?:[^a-z0-9]|$)")
_VQ = re.compile(r"(?i)(?:^|[^a-z0-9])vq\d*")


def rejection_reason(name: str) -> str | None:
    """None when the file may be uploaded. Otherwise a short reason."""
    path = Path(name)
    if any(part == ".." for part in path.parts):
        return "path escapes the manifest tree"
    base = path.name.lower()
    if _FULL.search(path.name):
        return "full-precision name"
    suffix = path.suffix.lower()
    if suffix == ".safetensors" or base.endswith(".safetensors"):
        return "safetensors"
    if suffix == ".md":
        return None
    if suffix == ".gguf":
        return None
    if "lecore" in base and _VQ.search(path.name):
        return None
    return "not a GGUF, lecore VQ artifact, or model card"


def guard(paths: list[str]) -> None:
    """Reject the batch when any path is full precision or not an allowed artifact."""
    bad = [(path, rejection_reason(path)) for path in paths]
    bad = [(path, reason) for path, reason in bad if reason]
    if bad:
        detail = "; ".join(f"{path} ({reason})" for path, reason in bad)
        raise ValueError(f"refusing full-precision or unknown files: {detail}")


def load_manifest(path: Path) -> list[dict]:
    """Model entries. Comments are examples and an empty list publishes nothing."""
    data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    if not isinstance(data, dict):
        raise ValueError("manifest must be a mapping")
    namespace = data.get("namespace") or NAMESPACE
    if namespace != NAMESPACE:
        raise ValueError(f"namespace must be {NAMESPACE}")
    models = data.get("models") or []
    if not isinstance(models, list):
        raise ValueError("models must be a list")
    return models


def _repo_id(name: str) -> str:
    if "/" in name:
        if not name.startswith(NAMESPACE + "/"):
            raise ValueError(f"repo must be under {NAMESPACE}")
        return name
    return f"{NAMESPACE}/{name}"


def _inside_root(path: Path, root: Path) -> Path:
    full = (root / path).resolve() if not path.is_absolute() else path.resolve()
    if full != root and root not in full.parents:
        raise ValueError(f"{path} escapes the working tree")
    return full


def _entries(models: list[dict], root: Path) -> list[tuple[str, list[tuple[Path, str]]]]:
    planned = []
    for model in models:
        if not isinstance(model, dict) or "repo" not in model:
            raise ValueError("each model needs a repo")
        repo = _repo_id(str(model["repo"]))
        files: list[tuple[Path, str]] = []
        card = model.get("card")
        if card:
            files.append((_inside_root(Path(str(card)), root), "README.md"))
        for item in model.get("files") or []:
            if isinstance(item, str):
                local, remote = item, Path(item).name
            else:
                local, remote = item["path"], item.get("repo_path") or Path(item["path"]).name
            files.append((_inside_root(Path(str(local)), root), str(remote)))
        guard([remote for _, remote in files])
        guard([str(local) for local, _ in files])
        for local, _remote in files:
            if not local.is_file():
                raise ValueError(f"missing file {local}")
        planned.append((repo, files))
    return planned


def notice(message: str) -> None:
    print(message)
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write(message + "\n")


def publish(manifest: Path, root: Path | None = None) -> int:
    """Upload cards and quantized files. Skip with a notice when HF_TOKEN is unset."""
    token = os.environ.get("HF_TOKEN", "").strip()
    models = load_manifest(manifest)
    root = (root or Path.cwd()).resolve()
    planned = _entries(models, root)
    if not token:
        notice("HF_TOKEN is unset; skipping Hugging Face publish.")
        return 0
    if not planned:
        notice("publish manifest has no models; nothing to upload.")
        return 0
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    for repo, files in planned:
        try:
            api.create_repo(repo_id=repo, repo_type="model", exist_ok=True, private=False)
            for local, remote in files:
                api.upload_file(
                    path_or_fileobj=str(local),
                    path_in_repo=remote,
                    repo_id=repo,
                    repo_type="model",
                    commit_message="Publish quantized artifacts",
                )
        except Exception as exc:
            text = str(exc).replace(token, "***")
            print(f"publish failed for {repo}: {type(exc).__name__}: {text}", file=sys.stderr)
            return 1
        print(f"published {len(files)} files to {repo}")
    return 0


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description="Publish quantized manifest artifacts to staccs.")
    parser.add_argument("manifest", type=Path, nargs="?", default=Path("publish/manifest.yaml"))
    args = parser.parse_args(argv)
    try:
        return publish(args.manifest)
    except ValueError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
