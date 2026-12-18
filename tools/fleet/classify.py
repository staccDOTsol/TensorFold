"""Classify one fleet repo from an HF payload or a local checkpoint directory."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field

from families import family_and_engine, model_type_of
from formats import Hit, choose_primary, detect, is_full, is_quantized

_ABLIT = re.compile(r"obliterat|abliterat|(?<![a-z])ablit(?![a-z])", re.IGNORECASE)
_DROP = frozenset({
    "abliterated", "obliterated", "uncensored", "ablit", "qwencoin", "leanify",
    "safetensors", "gguf", "mlx", "lecore", "qwork", "assimilated", "infmem",
    "mxfp8", "mxfp4", "bf16", "fp8", "fp16", "fp32", "hrr",
    "vq10sh12", "vq11cal", "iq4nl", "iq4", "q8", "q4",
    "q4_k_xl", "q4_k_m", "q4_k_s", "q8_0", "q6_k", "q5_k_m", "q5_k_s", "q5_0", "q4_0",
    "q3_k_m", "q3_k_l", "q3_k_s", "q2_k", "iq4_nl", "iq4_xs", "ud",
    "3bit", "3.1bpw", "3.5bpw", "ssd", "ple", "atx", "10gb", "12gb",
})
_CARD_HINT = re.compile(
    r"[^.!]{20,90}\b(ROCm|WebGPU|Windows|MLX)\b[^.!]{0,120}[.!]",
    re.IGNORECASE,
)


@dataclass
class Profile:
    repo: str
    kind: str = "model"
    pipeline: str = ""
    tier_note: str = ""
    family: str = "unknown"
    engine: str | None = None
    format: str = "unknown"
    formats: list[str] = field(default_factory=list)
    quantized: bool = False
    full_precision: bool = False
    abliterated: bool = False
    base: str = ""
    param_count: int | None = None
    bytes_on_disk: int | None = None
    weight_bytes: int | None = None
    card_note: str = ""
    model_type: str = ""

    def to_json(self) -> dict:
        data = asdict(self)
        return data


def classify(source: dict) -> Profile:
    """Family, format and size for one HF payload or local directory listing."""
    repo = str(source.get("repo") or "local")
    kind = str(source.get("kind") or "model")
    config = source.get("config") if isinstance(source.get("config"), dict) else None
    gguf = source.get("gguf") if isinstance(source.get("gguf"), dict) else None
    siblings = [str(s) for s in (source.get("siblings") or [])]
    library = str(source.get("library") or "")
    hits = detect(
        repo,
        config,
        siblings,
        source.get("safetensors"),
        gguf,
        library,
        source.get("tags"),
        str(source.get("card_text") or ""),
    ) if kind == "model" else []
    hits = _extra_hits(hits, source, siblings)
    primary = choose_primary(hits, repo) if hits else Hit("unknown", "unknown", "none")
    primary = _promote(primary, source)
    family, engine = family_and_engine(repo, config, gguf, source.get("tags")) if kind == "model" else ("", None)
    params = _params(source, gguf)
    weight = _weight(primary, gguf, source.get("used_storage"), siblings)
    return Profile(
        repo=repo,
        kind=kind,
        pipeline=str(source.get("pipeline") or ""),
        tier_note=str(source.get("tier_note") or ""),
        family=family,
        engine=engine,
        format=primary.fmt,
        formats=[h.fmt for h in hits],
        quantized=is_quantized(primary.fmt) if kind == "model" else False,
        full_precision=is_full(primary.fmt) if kind == "model" else False,
        abliterated=bool(_ABLIT.search(repo)),
        base=base_key(repo, family) if kind == "model" else "",
        param_count=params,
        bytes_on_disk=_positive(source.get("used_storage")),
        weight_bytes=weight,
        card_note=card_note(str(source.get("card_text") or ""), source.get("tags")),
        model_type=model_type_of(config, gguf) if kind == "model" else "",
    )


def _extra_hits(hits: list[Hit], source: dict, siblings: list[str]) -> list[Hit]:
    """HRR and PyTorch checkpoints that never published a config.json."""
    if any(h.kind == "quantized" or h.kind == "full" for h in hits):
        return hits
    tags = {str(tag).lower() for tag in (source.get("tags") or [])}
    paths = " ".join(siblings).lower()
    if "hrr" in tags or "/hrr/" in paths or paths.endswith("hrr"):
        return hits + [Hit("lecore-hrr", "quantized", "tags")]
    if any(name.lower().endswith(".pt") for name in siblings):
        return hits + [Hit("pytorch", "unknown", "file")]
    return hits


def _promote(primary: Hit, source: dict) -> Hit:
    """modelopt without an algo, when the card says NVFP4, is the Inkling/Caveling pack."""
    if primary.fmt != "modelopt":
        return primary
    tags = {str(tag).lower() for tag in (source.get("tags") or [])}
    text = str(source.get("card_text") or "").lower()
    if "nvfp4" in tags or "nvfp4" in text:
        return Hit("modelopt-nvfp4", "quantized", "tags")
    return primary


def base_key(repo: str, family: str) -> str:
    """Group abliterations and quants of one checkpoint. Packaging tokens are dropped."""
    name = repo.split("/")[-1].lower().replace("_", "-")
    name = re.sub(r"abliterated-[a-z0-9]+", "", name)
    name = re.sub(r"q\d+-k-(?:xl|m|s)", "", name)
    name = re.sub(r"iq\d+-(?:nl|xs)", "", name)
    parts = []
    for part in name.split("-"):
        if not part or part in _DROP or re.fullmatch(r"v\d+", part):
            continue
        parts.append(part)
    return f"{family}:{'-'.join(parts)}"


_TAG_KEYS = ("rocm", "webgpu", "windows", "mlx", "onnx")


def card_note(text: str, tags: list | None = None) -> str:
    """A short card line. Platform tags come first; the body skips HTML comments."""
    found = []
    for tag in tags or []:
        low = str(tag).lower()
        if low in _TAG_KEYS and low not in found:
            found.append(low)
    body = re.sub(r"^---\n.*?\n---\n", "", text or "", count=1, flags=re.S)
    for line in (text or "").splitlines():
        low = line.strip().lstrip("-").strip().lower()
        if low in _TAG_KEYS and low not in found:
            found.append(low)
    body = re.sub(r"<!--.*?-->", " ", body, flags=re.S)
    blob = re.sub(r"\s+", " ", body).strip()
    hinted = _CARD_HINT.search(blob[:4000])
    sentence = ""
    if hinted and "<" not in hinted.group(0) and len(hinted.group(0).strip()) >= 40:
        sentence = hinted.group(0).strip()
    if not sentence:
        lines = []
        for line in body.splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith(("#", "|", "```", "- ", ">")):
                continue
            lines.append(stripped)
            if len(" ".join(lines)) > 220:
                break
        sentence = re.sub(r"\s+", " ", " ".join(lines)).strip()
    prefix = ("card tags: " + ", ".join(found) + ". ") if found else ""
    return (prefix + sentence).strip()[:280]


def _params(source: dict, gguf: dict | None) -> int | None:
    st = source.get("safetensors")
    if isinstance(st, dict) and isinstance(st.get("total"), int) and st["total"] > 0:
        return st["total"]
    if isinstance(gguf, dict) and isinstance(gguf.get("total"), int) and gguf["total"] > 0:
        return gguf["total"]
    return _positive(source.get("tsv_params"))


def _weight(primary: Hit, gguf: dict | None, used: object, siblings: list[str]) -> int | None:
    """Fit size: HF's GGUF file when it is a real weight, else the repo's used storage."""
    size = (gguf or {}).get("totalFileSize") if isinstance(gguf, dict) else None
    disk = _positive(used)
    gguf_like = primary.fmt.startswith("gguf") or primary.fmt.startswith("lecore-vq")
    if gguf_like and isinstance(size, int) and size >= 2 * (1024 ** 3):
        return size
    if gguf_like and isinstance(size, int) and size > 0 and disk is None:
        return size
    return disk or (size if isinstance(size, int) and size > 0 else None)


def _positive(value: object) -> int | None:
    if isinstance(value, int) and value > 0:
        return value
    if isinstance(value, str) and value.isdigit() and int(value) > 0:
        return int(value)
    return None
