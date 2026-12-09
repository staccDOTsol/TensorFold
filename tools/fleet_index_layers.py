"""Seven fleet-index layers for one Hugging Face model. No network and no weights."""

from __future__ import annotations

import re

from backend.registry import QUANTIZED_FORMATS

# The ROCm registry's on-the-fly formats. tensorfold is true only for one of these.
TENSORFOLD_FORMATS = QUANTIZED_FORMATS
CORE_LAYERS = ("quantized", "tensorfold", "deploy")
LAYERS = ("qwencoin", "qwork", "leanify", "abliterated", "quantized", "tensorfold", "deploy")
# Report sections. The first four are buckets; a model is listed in the first one it matches.
REPORT_ORDER = ("qwencoin", "qwork", "leanify", "everything else", "ablit", "quantized", "tensorfold")
_FULL = ("bf16", "fp16", "fp32", "f16", "f32")
_QUANT_TOKENS = (
    "mxfp8", "mxfp4", "nvfp4", "fp8", "e4m3",
    "q2_k", "q3_k", "q4_0", "q4_k", "q5_0", "q5_k", "q6_k", "q8_0",
    "iq2", "iq3", "iq4",
)


def has_token(text: str, token: str) -> bool:
    """True when token is a name of its own, not a prefix of a longer word."""
    return re.search(rf"(?i)(?:^|[^a-z0-9]){re.escape(token)}(?:[^a-z0-9]|$)", text) is not None


def _joined(model: dict, *, card: bool) -> str:
    """Identity checks read the card. Format checks use the repo, tags, files, and config."""
    files = " ".join(model.get("files") or [])
    tags = " ".join(model.get("tags") or [])
    parts = [model.get("repo") or "", tags, files, model.get("library") or ""]
    if card:
        parts.append(model.get("card") or "")
    return "\n".join(parts)


def _full_name(name: str) -> bool:
    return any(has_token(name, token) for token in _FULL)


def _config_quant(config: dict | None) -> str:
    if not isinstance(config, dict):
        return ""
    found = []
    quant = config.get("quantization_config") or config.get("quantization")
    if isinstance(quant, dict):
        for key in ("quant_method", "quant_algo", "bits", "group_size", "groupsize", "mode", "scale_fmt"):
            if key in quant:
                found.append(f"{key}={quant[key]}")
    text = config.get("text_config")
    if isinstance(text, dict):
        found.append(_config_quant(text))
    return " ".join(found)


def tensorfold_formats(model: dict) -> list[str]:
    """Supported formats named by the repo, tags, filenames, or config, not README prose."""
    text = _joined(model, card=False) + "\n" + _config_quant(model.get("config"))
    files = [name.lower() for name in model.get("files") or []]
    library = (model.get("library") or "").lower()
    ggufish = library == "gguf" or has_token(text, "gguf") or any(name.endswith(".gguf") for name in files)
    found: list[str] = []
    if (has_token(text, "fp8") or has_token(text, "e4m3")) and not has_token(text, "mxfp8") and not has_token(text, "e5m2"):
        found.append("fp8-e4m3")
    if has_token(text, "mxfp4"):
        found.append("mxfp4")
    if has_token(text, "q4_k"):
        found.append("gguf-q4_k")
    if has_token(text, "q8_0") or (ggufish and has_token(text, "q8")):
        found.append("gguf-q8_0")
    if has_token(text, "iq4_nl") or has_token(text, "iq4nl"):
        found.append("gguf-iq4_nl")
    if has_token(text, "lecore") and re.search(r"(?i)(?:^|[^a-z0-9])vq\d*", text):
        found.append("lecore-vq")
    mlx = library == "mlx" or has_token(text, "mlx")
    affine = has_token(text, "affine") or has_token(text, "lecore") or "bits=" in text or "group_size=" in text
    if mlx and affine and not _full_name(model.get("repo") or ""):
        found.append("mlx-affine")
    order = {name: index for index, name in enumerate(TENSORFOLD_FORMATS)}
    return sorted(set(found), key=lambda name: order.get(name, 99))


def _quant_signal(model: dict, formats: list[str]) -> bool:
    if formats:
        return True
    text = _joined(model, card=False) + "\n" + _config_quant(model.get("config"))
    if any(has_token(text, token) for token in _QUANT_TOKENS):
        return True
    if re.search(r"(?i)(?:^|[^a-z0-9])\d+(?:\.\d+)?bpw(?:[^a-z0-9]|$)", text):
        return True
    if has_token(text, "lecore"):
        return True
    for name in model.get("files") or []:
        if name.lower().endswith(".gguf") and not _full_name(name):
            return True
    return False


def _deploy(model: dict, formats: list[str]) -> bool:
    files = model.get("files") or []
    card = (model.get("card") or "").strip()
    has_card = bool(card) or any(name.lower().endswith("readme.md") for name in files)
    gguf = any(name.lower().endswith(".gguf") and not _full_name(name) for name in files)
    mlx = "mlx-affine" in formats and any(name.lower().endswith((".safetensors", ".npz")) for name in files)
    return has_card and (gguf or mlx)


def evaluate(model: dict) -> dict:
    """Layer booleans, the bucket, and any missing core layers for one model."""
    text = _joined(model, card=True)
    formats = tensorfold_formats(model)
    layers = {
        "qwencoin": has_token(text, "qwencoin"),
        "qwork": has_token(text, "qwork"),
        "leanify": has_token(text, "leanify"),
        "abliterated": bool(re.search(r"(?i)abliterat|obliterat|(?<![a-z0-9])ablit(?![a-z0-9])", text)),
        "quantized": _quant_signal(model, formats),
        "tensorfold": bool(formats),
        "deploy": _deploy(model, formats),
    }
    if layers["qwencoin"]:
        bucket = "qwencoin"
    elif layers["qwork"]:
        bucket = "qwork"
    elif layers["leanify"]:
        bucket = "leanify"
    else:
        bucket = "everything else"
    missing = [layer for layer in CORE_LAYERS if not layers[layer]]
    if model.get("fetch_error"):
        missing = list(CORE_LAYERS)
        layers = {layer: False for layer in LAYERS}
    return {
        "repo": model.get("repo") or "",
        "bucket": bucket if not model.get("fetch_error") else "everything else",
        "layers": layers,
        "formats": [] if model.get("fetch_error") else formats,
        "missing": missing,
        "collections": list(model.get("collections") or []),
        "fetch_error": model.get("fetch_error") or "",
    }


def new_gaps(results: list[dict], baseline: dict) -> list[tuple[str, str]]:
    """Missing core layers that the baseline does not already record for that model."""
    known = baseline.get("models") or {}
    found = []
    for result in results:
        allowed = set(known.get(result["repo"]) or [])
        for layer in result["missing"]:
            if layer not in allowed:
                found.append((result["repo"], layer))
    return found


def baseline_document(results: list[dict], owner: str, generated_at: str) -> dict:
    """Known gaps only. A model with every core layer present is not listed."""
    models = {result["repo"]: list(result["missing"]) for result in results if result["missing"]}
    return {
        "owner": owner,
        "generated_at": generated_at,
        "core_layers": list(CORE_LAYERS),
        "model_count": len(results),
        "gap_count": len(models),
        "models": dict(sorted(models.items())),
    }


def render_markdown(results: list[dict], *, owner: str, strict: bool) -> str:
    """Sections in report order: identity buckets, then ablit, quantized, and tensorfold."""
    failing = [result for result in results if result["missing"]]
    lines = [
        f"# Fleet index ({owner})",
        "",
        f"Models: {len(results)}. Missing a core layer: {len(failing)}. Core layers: {', '.join(CORE_LAYERS)}.",
        f"Strict: {'fail' if failing else 'pass'}." if strict else "Strict: not requested (baseline compares known gaps).",
        "",
    ]
    by_bucket = {bucket: [] for bucket in REPORT_ORDER[:4]}
    for result in results:
        by_bucket[result["bucket"]].append(result)
    for bucket in REPORT_ORDER[:4]:
        rows = by_bucket[bucket]
        lines.append(f"## {bucket}")
        lines.append("")
        layer_name = bucket if bucket in ("qwencoin", "qwork", "leanify") else ""
        matched = sum(result["layers"][layer_name] for result in results) if layer_name else len(rows)
        if layer_name:
            lines.append(f"{len(rows)} models in this bucket. {matched} models match the layer.")
        else:
            lines.append(f"{len(rows)} models.")
        lines.append("")
        lines.append("| model | qwencoin | qwork | leanify | ablit | quantized | tensorfold | deploy | missing |")
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for result in rows:
            layers = result["layers"]
            lines.append(
                "| {repo} | {qwencoin} | {qwork} | {leanify} | {ablit} | {quantized} | {tensorfold} | {deploy} | {missing} |".format(
                    repo=result["repo"],
                    qwencoin=_mark(layers["qwencoin"]),
                    qwork=_mark(layers["qwork"]),
                    leanify=_mark(layers["leanify"]),
                    ablit=_mark(layers["abliterated"]),
                    quantized=_mark(layers["quantized"]),
                    tensorfold=_mark(layers["tensorfold"]),
                    deploy=_mark(layers["deploy"]),
                    missing=", ".join(result["missing"]) or "-",
                )
            )
        lines.append("")
    ablit = [result["repo"] for result in results if result["layers"]["abliterated"]]
    lines.append("## ablit")
    lines.append("")
    lines.append(f"{len(ablit)} models are abliterated or obliterated.")
    lines.extend(f"- {repo}" for repo in ablit)
    lines.append("")
    for layer, heading in (("quantized", "quantized"), ("tensorfold", "tensorfold")):
        missing = [result["repo"] for result in results if layer in result["missing"]]
        lines.append(f"## {heading}")
        lines.append("")
        lines.append(f"Missing {layer}: {len(missing)}.")
        lines.extend(f"- {repo}" for repo in missing)
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_csv(results: list[dict]) -> str:
    """One row per model, buckets first and then the layer columns."""
    import csv
    import io

    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(["repo", "bucket", *LAYERS, "formats", "missing", "collections", "fetch_error"])
    for result in results:
        writer.writerow([
            result["repo"],
            result["bucket"],
            *[int(result["layers"][layer]) for layer in LAYERS],
            " ".join(result["formats"]),
            " ".join(result["missing"]),
            " ".join(result["collections"]),
            result["fetch_error"],
        ])
    return buffer.getvalue()


def _mark(value: bool) -> str:
    return "yes" if value else "no"
