"""Hugging Face API reads. Tests pass payloads through ``source_from_api`` and do not call ``fetch``."""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request

UA = "tensorfold-fleet/0.1"
API = "https://huggingface.co/api/models/"
RAW = "https://huggingface.co/"

_GGUF_KEEP = ("total", "architecture", "totalFileSize", "context_length")
_QUANT_KEEP = ("quant_method", "quant_algo", "bits", "group_size", "groupsize", "scale_fmt", "mode")


def source_from_api(repo: str, payload: dict, tsv: dict | None = None, card_text: str = "") -> dict:
    """The classify() dict for one ``/api/models`` payload. Drops chat templates."""
    row = tsv or {}
    gguf = payload.get("gguf") if isinstance(payload.get("gguf"), dict) else None
    if isinstance(gguf, dict):
        gguf = {key: gguf[key] for key in _GGUF_KEEP if key in gguf}
    config = _slim_config(payload.get("config"))
    siblings = []
    for item in payload.get("siblings") or []:
        if isinstance(item, dict) and item.get("rfilename"):
            siblings.append(str(item["rfilename"]))
        elif isinstance(item, str):
            siblings.append(item)
    card = payload.get("cardData") if isinstance(payload.get("cardData"), dict) else {}
    return {
        "repo": repo,
        "kind": row.get("kind") or "model",
        "pipeline": payload.get("pipeline_tag") or row.get("pipeline") or "",
        "tier_note": row.get("note") or "",
        "config": config,
        "siblings": siblings,
        "safetensors": payload.get("safetensors") if isinstance(payload.get("safetensors"), dict) else None,
        "gguf": gguf,
        "used_storage": payload.get("usedStorage") if isinstance(payload.get("usedStorage"), int) else None,
        "library": payload.get("library_name") or "",
        "tags": list(payload.get("tags") or []),
        "base_model": card.get("base_model") or "",
        "card_text": card_text,
        "tsv_params": row.get("params") or None,
    }


def fetch_source(repo: str, tsv: dict | None = None, timeout: float = 60) -> dict:
    """GET the model record and the first slice of README.md."""
    payload = _get_json(API + repo, timeout)
    card = ""
    try:
        card = _get_text(f"{RAW}{repo}/resolve/main/README.md", timeout, limit=8000)
    except urllib.error.HTTPError:
        card = ""
    except urllib.error.URLError:
        card = ""
    return source_from_api(repo, payload, tsv, card)


def _slim_config(config: object) -> dict | None:
    if not isinstance(config, dict):
        return None
    keep = ("model_type", "architectures", "num_experts", "num_local_experts", "torch_dtype")
    out = {key: config[key] for key in keep if key in config}
    text = config.get("text_config")
    if isinstance(text, dict):
        slim = {key: text[key] for key in ("model_type", "num_experts", "num_local_experts") if key in text}
        quant = _slim_quant(text.get("quantization_config"))
        if quant:
            slim["quantization_config"] = quant
        if slim:
            out["text_config"] = slim
    quant = _slim_quant(config.get("quantization_config"))
    if quant:
        out["quantization_config"] = quant
    quant_alt = _slim_quant(config.get("quantization"))
    if quant_alt:
        out["quantization"] = quant_alt
    return out


def _slim_quant(raw: object) -> dict | None:
    if not isinstance(raw, dict):
        return None
    out = {key: raw[key] for key in _QUANT_KEEP if key in raw}
    return out or None


def _get_json(url: str, timeout: float) -> dict:
    body = _get_text(url, timeout, limit=None)
    data = json.loads(body)
    if not isinstance(data, dict):
        raise ValueError(f"expected an object from {url}")
    return data


def _get_text(url: str, timeout: float, limit: int | None) -> str:
    delay = 1.0
    last: Exception | None = None
    for _ in range(4):
        req = urllib.request.Request(url, headers={"User-Agent": UA})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as response:
                raw = response.read() if limit is None else response.read(limit)
                return raw.decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            last = exc
            if exc.code not in (429, 500, 502, 503, 504):
                raise
        except urllib.error.URLError as exc:
            last = exc
        time.sleep(delay)
        delay *= 2
    assert last is not None
    raise last
