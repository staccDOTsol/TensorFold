"""Read a local checkpoint directory into the dict ``classify`` expects."""

from __future__ import annotations

import json
from pathlib import Path


def read_local(path: Path) -> dict:
    """config.json, weight filenames and byte sizes under ``path``."""
    root = path if path.is_dir() else path.parent
    config = _read_json(root / "config.json")
    siblings: list[str] = []
    used = 0
    weight = 0
    if root.is_dir():
        for file in root.rglob("*"):
            if not file.is_file():
                continue
            rel = file.relative_to(root).as_posix()
            siblings.append(rel)
            size = file.stat().st_size
            used += size
            if _weight_file(rel):
                weight += size
    card = ""
    readme = root / "README.md"
    if readme.is_file():
        card = readme.read_text(encoding="utf-8", errors="replace")[:8000]
    repo = str((config or {}).get("_name_or_path") or root.name)
    return {
        "repo": repo,
        "kind": "model",
        "config": config,
        "siblings": siblings,
        "safetensors": None,
        "gguf": {"totalFileSize": weight} if weight else None,
        "used_storage": used or None,
        "library": "",
        "tags": [],
        "card_text": card,
        "pipeline": "",
        "tier_note": "",
    }


def _read_json(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError:
        return None
    return data if isinstance(data, dict) else None


def _weight_file(rel: str) -> bool:
    low = rel.lower()
    if low.endswith(".gguf"):
        return True
    if not low.endswith(".safetensors"):
        return False
    return "circuit" not in low and "aichat" not in low
