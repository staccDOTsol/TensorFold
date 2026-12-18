"""Weight-format ids from a repo id, config.json, filenames and safetensors dtypes."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Longer names first so q4_k_xl wins over a shorter prefix.
_GGUF_QUANTS = (
    "iq4_nl", "iq4_xs", "iq3_xxs", "iq3_m", "iq2_xxs",
    "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q5_0",
    "q4_k_xl", "q4_k_m", "q4_k_s", "q4_0",
    "q3_k_l", "q3_k_m", "q3_k_s", "q2_k",
)

_FULL = frozenset({"bf16", "f16", "f32"})
_QUANT_KEYS = ("quant_method", "quant_algo", "bits", "group_size", "groupsize", "scale_fmt", "mode")


@dataclass(frozen=True)
class Hit:
    fmt: str
    kind: str  # quantized | full
    source: str


def slim_quant(config: dict | None) -> dict | None:
    """The quantization fields the classifier reads, without per-module lists."""
    cfg = config or {}
    raw = cfg.get("quantization_config")
    if not isinstance(raw, dict):
        text = cfg.get("text_config")
        raw = text.get("quantization_config") if isinstance(text, dict) else None
    if not isinstance(raw, dict):
        raw = cfg.get("quantization") if isinstance(cfg.get("quantization"), dict) else None
    if not isinstance(raw, dict):
        return None
    out = {key: raw[key] for key in _QUANT_KEYS if key in raw}
    return out or None


def detect(
    repo: str,
    config: dict | None,
    siblings: list[str],
    safetensors: dict | None,
    gguf: dict | None,
    library: str,
    tags: list | None = None,
    card_text: str = "",
) -> list[Hit]:
    """Every format this repo is carrying, quantized hits before a full-precision copy."""
    hits: list[Hit] = []
    low = repo.lower()
    ggufish = "gguf" in low or library.lower() == "gguf" or any(name.lower().endswith(".gguf") for name in siblings)
    ternary_tags = {str(tag).lower() for tag in (tags or [])}
    if ggufish and (
        "ternary" in ternary_tags
        or re.search(r"(?<![a-z0-9])p?tq1_0(?![a-z0-9])", low + "\n" + card_text.lower())
    ):
        hits.append(Hit("gguf-tq1_0", "quantized", "tags"))
    if re.search(r"(?:^|[-_/])hrr(?:[-_/]|$)", low) or low.endswith("-hrr"):
        hits.append(Hit("lecore-hrr", "quantized", "repo"))
    vq = re.search(r"vq(\d+)([a-z0-9]*)", low)
    if vq:
        hits.append(Hit(f"lecore-vq{vq.group(1)}{vq.group(2)}", "quantized", "repo"))
    for name in siblings:
        hit = _from_filename(name)
        if hit and hit.fmt not in {h.fmt for h in hits}:
            hits.append(hit)
    named_gguf = _from_repo_gguf(low, siblings, library)
    if named_gguf and named_gguf.fmt not in {h.fmt for h in hits}:
        hits.append(named_gguf)
    qhit = _from_quant(slim_quant(config), library or "", low)
    if qhit and qhit.fmt not in {h.fmt for h in hits}:
        hits.append(qhit)
    dhit = _from_dtypes(safetensors)
    if dhit and dhit.fmt not in {h.fmt for h in hits}:
        hits.append(dhit)
    if gguf and not any(h.source == "gguf" or h.fmt.startswith("gguf-") or h.fmt.startswith("lecore-vq") for h in hits):
        # A GGUF repo whose names did not include a quant token.
        hits.append(Hit("gguf", "quantized", "gguf"))
    named = _from_repo_tokens(low)
    if named and named.fmt not in {h.fmt for h in hits}:
        hits.append(named)
    return hits


# A named quant beats a generic "gguf" / "gguf-ud" hit even when the repo id says GGUF or UD.
_PREFERRED = (
    "gguf-q4_k_m", "gguf-ud-q4_k_m", "gguf-iq4_nl", "gguf-q4_k_xl", "gguf-ud-q4_k_xl",
    "gguf-q5_k_m", "gguf-q6_k", "gguf-q8_0", "gguf-q5_k_s", "gguf-q6_k",
)
_GENERIC = frozenset({"gguf", "gguf-ud"})


def choose_primary(hits: list[Hit], repo: str) -> Hit:
    """The quantized format named by the repo when one exists, else the first full-precision hit."""
    quants = [h for h in hits if h.kind == "quantized"]
    if not quants:
        fulls = [h for h in hits if h.kind == "full"]
        if fulls:
            return fulls[0]
        return Hit("unknown", "unknown", "none")
    folded = repo.lower().replace("-", "").replace("_", "")
    prefer = {fmt: index for index, fmt in enumerate(_PREFERRED)}

    def rank(hit: Hit) -> tuple[int, int, int]:
        token = hit.fmt.replace("gguf-ud-", "").replace("gguf-", "").replace("lecore-", "")
        token = token.replace("_", "").replace("-", "")
        if hit.fmt in _GENERIC:
            named = 3
        elif token and token in folded and token not in ("ud", "gguf"):
            named = 0
        else:
            named = 1
        return (named, prefer.get(hit.fmt, 50), hits.index(hit))

    return sorted(quants, key=rank)[0]


def _from_repo_gguf(low: str, siblings: list[str], library: str) -> Hit | None:
    """Quant token written in the repo id (``IQ4``, ``Q8``, ``3.1bpw``) when filenames are silent."""
    ggufish = "gguf" in low or library.lower() == "gguf" or any(name.lower().endswith(".gguf") for name in siblings)
    if not ggufish:
        return None
    flat = low.replace("-", "_")
    ud = bool(re.search(r"(?:^|[^a-z0-9])ud(?:[^a-z0-9]|$)", flat))
    if re.search(r"iq4_nl", flat) or re.search(r"(?:^|[^a-z0-9])iq4(?:[^a-z0-9]|$)", flat):
        return Hit("gguf-iq4_nl", "quantized", "repo")
    if re.search(r"(?:^|[^a-z0-9])q8(?:[^a-z0-9]|$)", flat) or "q8_0" in flat:
        return Hit(f"gguf-{'ud-' if ud else ''}q8_0", "quantized", "repo")
    bpw = re.search(r"(\d+(?:\.\d+)?)bpw", flat)
    if bpw:
        return Hit(f"gguf-{'ud-' if ud else ''}{bpw.group(1)}bpw", "quantized", "repo")
    if re.search(r"q4_k_xl", flat):
        return Hit(f"gguf-{'ud-' if ud else ''}q4_k_xl", "quantized", "repo")
    if re.search(r"q4_k_m", flat):
        return Hit(f"gguf-{'ud-' if ud else ''}q4_k_m", "quantized", "repo")
    return None


def _from_filename(name: str) -> Hit | None:
    low = name.lower()
    if low.endswith(".gguf"):
        return _gguf_name(low)
    return None


def _gguf_name(low: str) -> Hit | None:
    flat = low.replace("-", "_")
    ud = bool(re.search(r"(?:^|[^a-z0-9])ud(?:[^a-z0-9]|$)", flat))
    if re.search(r"(?:^|[^a-z0-9])p?tq1_0(?:[^a-z0-9]|$)", flat):
        return Hit(f"gguf-{'ud-' if ud else ''}tq1_0", "quantized", "gguf")
    for quant in _GGUF_QUANTS:
        if re.search(rf"(?:^|[^a-z0-9]){quant}(?:[^a-z0-9]|$)", flat):
            fmt = f"gguf-{'ud-' if ud else ''}{quant}"
            return Hit(fmt, "quantized", "gguf")
    bpw = re.search(r"(\d+(?:\.\d+)?)bpw", flat)
    if bpw:
        prefix = "gguf-ud-" if ud else "gguf-"
        return Hit(f"{prefix}{bpw.group(1)}bpw", "quantized", "gguf")
    if ud:
        return Hit("gguf-ud", "quantized", "gguf")
    if re.search(r"(?:^|[^a-z0-9])bf16(?:[^a-z0-9]|$)", flat):
        return Hit("bf16", "full", "gguf")
    if re.search(r"(?:^|[^a-z0-9])f16(?:[^a-z0-9]|$)", flat):
        return Hit("f16", "full", "gguf")
    if re.search(r"(?:^|[^a-z0-9])f32(?:[^a-z0-9]|$)", flat):
        return Hit("f32", "full", "gguf")
    return Hit("gguf", "quantized", "gguf")


def _from_quant(quant: dict | None, library: str, repo: str) -> Hit | None:
    if not quant:
        return None
    method = str(quant.get("quant_method") or "").lower()
    algo = str(quant.get("quant_algo") or "").lower()
    scale = str(quant.get("scale_fmt") or "").lower()
    if method == "mxfp4" or algo in ("mxfp4", "nvfp4"):
        if method == "modelopt" or algo == "nvfp4":
            return Hit("modelopt-nvfp4", "quantized", "config")
        return Hit("mxfp4", "quantized", "config")
    if method == "fp8" and scale in ("ue8m0", "mxfp8"):
        return Hit("mxfp8", "quantized", "config")
    if method == "fp8" or algo == "fp8":
        return Hit("fp8", "quantized", "config")
    if method == "modelopt" and "fp8" in algo:
        return Hit("modelopt-fp8", "quantized", "config")
    bits = quant.get("bits")
    if isinstance(bits, int):
        group = quant.get("group_size") or quant.get("groupsize")
        affine = str(quant.get("mode") or "").lower().startswith("affine")
        implicit_mlx = not method and isinstance(group, int)
        mlx = library.lower() == "mlx" or "mlx" in repo or affine or implicit_mlx
        if mlx and isinstance(group, int):
            return Hit(f"mlx-q{bits}g{group}", "quantized", "config")
        if mlx:
            return Hit(f"mlx-q{bits}", "quantized", "config")
        if isinstance(group, int):
            return Hit(f"int{bits}-g{group}", "quantized", "config")
        return Hit(f"int{bits}", "quantized", "config")
    if method:
        return Hit(method.replace("_", "-"), "quantized", "config")
    return None


def _from_dtypes(safetensors: dict | None) -> Hit | None:
    params = (safetensors or {}).get("parameters") if isinstance(safetensors, dict) else None
    if not isinstance(params, dict) or not params:
        return None
    ranked = sorted(((int(v), str(k).upper()) for k, v in params.items()), reverse=True)
    top = ranked[0][1]
    if top in ("F8_E4M3", "F8_E5M2", "FP8"):
        return Hit("fp8", "quantized", "dtype")
    if top in ("BF16", "F16", "F32", "FP16", "FP32"):
        return Hit(top.lower().replace("fp16", "f16").replace("fp32", "f32"), "full", "dtype")
    if top in ("U8", "I8", "U4", "I4"):
        return Hit("packed-integer", "quantized", "dtype")
    return None


def _from_repo_tokens(low: str) -> Hit | None:
    folded = low.replace("_", "-")
    for token, fmt, kind in (
        ("mxfp8", "mxfp8", "quantized"),
        ("mxfp4", "mxfp4", "quantized"),
        ("-fp8", "fp8", "quantized"),
        ("-bf16", "bf16", "full"),
        ("-fp16", "f16", "full"),
        ("-fp32", "f32", "full"),
    ):
        if token in folded:
            return Hit(fmt, kind, "repo")
    return None


def is_full(fmt: str) -> bool:
    return fmt in _FULL


def is_quantized(fmt: str) -> bool:
    return fmt not in _FULL and fmt not in ("unknown", "pytorch")
