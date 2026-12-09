"""Owner model catalog and abliterated-first ranking. Sizes are inputs, not measurements."""

from .memory import (
    DEFAULT_CONTEXT,
    M3_PRO_BYTES,
    assess,
    kv_bytes,
    qwen3_counts,
)

# Name fragments the owner asked to prefer. Ranking only; it does not download a repo.
_UNCENSORED = ("abliterat", "obliterat", "heretic")


class KnownModel:
    """One published repo the selector can rank without opening the checkpoint."""

    def __init__(self, repo, family, backend, kind, weight_bytes, dims, uncensored, note, ple_ssd_bytes=0):
        self.repo = repo
        self.family = family
        self.backend = backend
        self.kind = kind
        self.weight_bytes = weight_bytes
        self.dims = dims
        self.uncensored = uncensored
        self.note = note
        self.ple_ssd_bytes = ple_ssd_bytes


def _qwen3_dims():
    return {
        "hidden": 5120, "layers": 64, "intermediate": 25600, "vocab": 151936,
        "heads": 64, "kv_heads": 8, "head_dim": 128, "tied": False, "full_layers": 64,
    }


def _gemma_dims():
    return {
        "hidden": 5376, "layers": 62, "intermediate": 21504, "vocab": 262208,
        "heads": 32, "kv_heads": 16, "head_dim": 128, "tied": True, "full_layers": 62,
    }


def _qwen4_dims():
    # Full-attention layers only. Recurrent linear-attention state is not in this KV term.
    return {
        "hidden": 2048, "layers": 10, "intermediate": 512, "vocab": 248320,
        "heads": 16, "kv_heads": 2, "head_dim": 256, "tied": False, "full_layers": 10,
    }


def owner_models():
    """Repos named for this Mac. DeepSeek V4 abliterations are listed so ranking can reject them."""
    return [
        KnownModel(
            "staccs/Qwen3-32B-lecore-mlx", "qwen3", "mlx", "lecore-mlx", 13_000_000_000,
            _qwen3_dims(), False,
            "mixed affine group 64, per-module 2/3/4-bit, embeddings 4-bit, lm_head 6-bit",
        ),
        KnownModel(
            "staccs/Qwen3-32B-lecore-19g-mlx", "qwen3", "mlx", "lecore-mlx", 18_620_000_000,
            _qwen3_dims(), False,
            "lecore export that stayed uniform 4-bit affine group 64, embeddings 4-bit, lm_head 6-bit",
        ),
        KnownModel(
            "staccs/Qwen3-32B-lecore-GGUF", "qwen3", "mps", "gguf", 13_120_000_000,
            _qwen3_dims(), False,
            "lecore K-quant companion; MPS keeps the full fp16 dequant resident, so this 32B export does not fit 36 GB",
        ),
        KnownModel(
            "staccs/gemma-3-27b-it-lecore-mlx", "gemma3", "mlx", "lecore-mlx", None,
            _gemma_dims(), False,
            "mixed affine group 64; MPS does not decode gemma3, use the MLX backend",
        ),
        KnownModel(
            "staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin", "qwen4_moe", "mlx", "ssd-ple",
            round(17.39 * 1024 ** 3), _qwen4_dims(), False,
            "3-bit affine core with per-module overrides; n-gram PLE stays on SSD via the repo loader",
            ple_ssd_bytes=round(19.37 * 1024 ** 3),
        ),
        KnownModel(
            "staccs/DeepSeek-V4.1-Flash-1017-abliterated-pqhaz-lecore-vq11cal-GGUF",
            "deepseek", "mps", "gguf-vq", 96_320_000_000, None, True,
            "abliterated vq11 GGUF; larger than 36 GB and not a K-quant this MPS path dequants",
        ),
    ]


def is_uncensored(name):
    """True when the repo id uses an abliterated, obliterated, or heretic marker."""
    text = name.lower()
    return any(marker in text for marker in _UNCENSORED)


def resident_bytes(model, seq=DEFAULT_CONTEXT):
    """Hot bytes for a known model, or (None, kv) when the catalog has no dims or no weight size."""
    dims = model.dims
    if not dims:
        return None, 0
    if model.kind == "gguf":
        params = qwen3_counts(
            dims["hidden"], dims["layers"], dims["intermediate"], dims["vocab"],
            dims["heads"], dims["kv_heads"], dims["head_dim"], dims["tied"],
        )
        kv = kv_bytes(dims["layers"], dims["kv_heads"], dims["head_dim"], seq)
        return params * 2 + kv, kv
    kv = kv_bytes(dims["full_layers"], dims["kv_heads"], dims["head_dim"], seq)
    if model.weight_bytes is None:
        return None, kv
    return model.weight_bytes + kv, kv


def fit_model(model, *, budget=M3_PRO_BYTES, seq=DEFAULT_CONTEXT):
    """assess() for a catalog row. Unknown weight bytes stay level unknown."""
    if model.kind == "gguf-vq":
        weights = model.weight_bytes or 0
        fit = assess(weights, budget=budget, label=model.repo, file_bytes=weights)
        fit.messages.insert(0, model.note)
        return fit
    resident, kv = resident_bytes(model, seq)
    if resident is None:
        fit = assess(0, budget=budget, kv=kv, label=model.repo)
        fit.level = "unknown"
        fit.messages = [f"{model.repo}: weight size is not in the catalog; inspect the files before loading"]
        return fit
    fit = assess(resident, budget=budget, kv=kv, file_bytes=model.weight_bytes or 0, label=model.repo)
    if model.ple_ssd_bytes:
        fit.messages.append(
            f"PLE table {model.ple_ssd_bytes} bytes is read from SSD and is not part of the resident set"
        )
    if model.kind == "gguf":
        fit.messages.append("fit counts every weight as resident float16 after dequant, plus the KV cache")
    return fit


def rank_models(models, *, budget=M3_PRO_BYTES, seq=DEFAULT_CONTEXT, prefer_uncensored=True):
    """Fitting rows first, then unknown, then refusals. Abliterated wins only inside the same place."""
    kind_rank = {"lecore-mlx": 0, "ssd-ple": 1, "gguf": 2, "gguf-vq": 3}
    scored = []
    for model in models:
        fit = fit_model(model, budget=budget, seq=seq)
        if fit.level == "refuse":
            place = 2
        elif fit.level == "unknown":
            place = 1
        else:
            place = 0
        prefer = 0 if prefer_uncensored and model.uncensored else 1
        resident, _kv = resident_bytes(model, seq)
        size = resident if resident is not None else 10 ** 18
        scored.append(((place, prefer, kind_rank.get(model.kind, 9), size, model.repo), model, fit))
    scored.sort(key=lambda item: item[0])
    return [(model, fit) for _, model, fit in scored]


def select_model(models, **kwargs):
    """The first ranked model, or None when the list is empty."""
    ranked = rank_models(models, **kwargs)
    return None if not ranked else ranked[0]
