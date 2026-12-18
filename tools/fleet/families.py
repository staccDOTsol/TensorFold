"""Fleet family names and the engine ``model_type`` they map to, when one exists."""

from __future__ import annotations

import re

# Config / GGUF architecture -> engine id. None means the parser may exist and no serve registry lists it.
ENGINE_BY_TYPE: dict[str, str | None] = {
    "qwen3": "qwen3",
    "qwen2": "qwen2",
    "qwen3_5": "qwen3_5",
    "qwen3_5_text": "qwen3_5",
    "qwen3_5_moe": "qwen3_5_moe",
    "qwen4": "qwen4",
    "qwen4_text": "qwen4",
    "qwen4_moe": "qwen4_moe",
    "qwen4_moe_text": "qwen4_moe",
    "qwen4_exp": "qwen4_exp",
    "qwen4exp": "qwen4_moe",
    "qwen35": "qwen3_5",
    "gemma4_text": "gemma4",
    "deepseek_v4": "deepseek_v41",
    "deepseek_v41": "deepseek_v41",
    "deepseek4": "deepseek_v41",
    "llama": "llama",
    "mistral": "mistral",
    "gpt_oss": None,
    "ergo": None,
    "inkling2": "inkling2",
    "inkling2_loop": "inkling2_loop",
    "gemma3": None,
    "gemma3_text": None,
    "gemma4": "gemma4",
    "glm5_next": "glm5_next",
    "flint": "flint",
    "nemotron_h": "nemotron_h",
    "minicpm": None,
    "minicpm5": None,
}

_MOE = re.compile(r"a\d+(?:\.\d+)?b", re.IGNORECASE)


def model_type_of(config: dict | None, gguf: dict | None) -> str:
    """``model_type`` from config.json, else the GGUF architecture, else empty."""
    cfg = config or {}
    if isinstance(cfg.get("model_type"), str) and cfg["model_type"]:
        return cfg["model_type"]
    text = cfg.get("text_config")
    if isinstance(text, dict) and isinstance(text.get("model_type"), str):
        return text["model_type"]
    arch = (gguf or {}).get("architecture")
    return arch if isinstance(arch, str) else ""


def _moe(repo: str, config: dict | None) -> bool:
    if _MOE.search(repo):
        return True
    cfg = config or {}
    for key in ("num_experts", "num_local_experts"):
        if isinstance(cfg.get(key), int) and cfg[key] > 1:
            return True
    text = cfg.get("text_config")
    if isinstance(text, dict):
        for key in ("num_experts", "num_local_experts"):
            if isinstance(text.get(key), int) and text[key] > 1:
                return True
    return False


def family_and_engine(
    repo: str,
    config: dict | None,
    gguf: dict | None,
    tags: list | None = None,
) -> tuple[str, str | None]:
    """Human fleet family and the engine id (None when no serve registry owns it)."""
    low = repo.lower()
    mt = model_type_of(config, gguf)
    if mt in ("clip", "mmproj"):
        mt = ""
    engine = ENGINE_BY_TYPE.get(mt, None) if mt in ENGINE_BY_TYPE else _engine_fallback(mt)
    family = _family_name(low, mt, _moe(repo, config), {str(tag).lower() for tag in (tags or [])})
    if mt in ENGINE_BY_TYPE:
        engine = ENGINE_BY_TYPE[mt]
    elif engine is None and mt == "":
        engine = _FAMILY_ENGINE.get(family)
    return family, engine


# Used when config.json names clip/mmproj or nothing, and the repo id is the family.
_FAMILY_ENGINE = {
    "qwen3.5-dense": "qwen3_5",
    "qwen3.8-dense": "qwen3_5",
    "qwen3.6-moe": "qwen3_5_moe",
    "qwen3.5-moe": "qwen3_5_moe",
    "qwen4-moe": "qwen4_moe",
    "qwen4-dense": "qwen4",
    "qwen3-dense": "qwen3",
    "qwen2.5": "qwen2",
    "qwq": "qwen2",
    "llama": "llama",
    "inkling": "inkling2_loop",
    "flint": "flint",
    "gemma4": "gemma4",
    "deepseek-v4.1": "deepseek_v41",
    "deepseek-r1-llama": "llama",
    "nemotron-super": "llama",
}


def _engine_fallback(model_type: str) -> str | None:
    if model_type.startswith("qwen3_5") or model_type == "qwen35":
        return "qwen3_5_moe" if model_type.endswith("moe") else "qwen3_5"
    if model_type in ("qwen4exp",) or model_type.startswith("qwen4_moe"):
        return "qwen4_moe"
    if model_type.startswith("gemma4"):
        return "gemma4"
    if model_type.startswith("qwen4"):
        return "qwen4"
    if model_type.startswith("inkling"):
        return "inkling2_loop"
    return None


def _family_name(low: str, model_type: str, moe: bool, tags: set[str] | None = None) -> str:
    tags = tags or set()
    if "dspark" in low:
        return "ergo-draft"
    if "inkling" in low or "caveling" in low or model_type.startswith("inkling"):
        return "inkling"
    if "qwen3.6" in low or "qwen3-6" in low or model_type == "qwen3_5_moe" and "3.6" in low:
        return "qwen3.6-moe"
    if "coder" in low and "qwen3" in low:
        return "qwen3-coder-moe"
    if model_type == "qwen3_5_moe" or (("qwen3.5" in low or "qwen3-5" in low) and moe):
        return "qwen3.5-moe"
    if "qwen3.8" in low or "qwen3-8" in low or "qwen3.8" in tags or "qwen3-8" in tags:
        return "qwen3.8-dense"
    if model_type in ("qwen3_5", "qwen3_5_text") or "qwen3.5" in low or "qwen3-5" in low:
        return "qwen3.5-dense"
    qwen4_moe = model_type in ("qwen4_moe", "qwen4_moe_text", "qwen4exp")
    named_moe = ("qwen4" in low or "tenet" in low or "cyber-frost" in low) and moe
    if qwen4_moe or named_moe:
        return "qwen4-moe"
    if "dflash" in low and "qwen4" in low:
        return "qwen4-moe"
    if model_type in ("qwen4", "qwen4_text") or "qwen4" in low:
        return "qwen4-dense"
    if model_type == "qwen4_exp" or "flash-next" in low or "flashnext" in low:
        return "qwen3.8-flash"
    if model_type == "qwen3" or re.search(r"qwen3(?![\.\d])", low):
        return "qwen3-dense"
    if "qwq" in low:
        return "qwq"
    if model_type == "qwen2" or "qwen2.5" in low or "qwen2-5" in low:
        return "qwen2.5"
    if "deepseek-v3" in low or model_type in ("deepseek_v3", "deepseek_v3_1"):
        return "deepseek-v3.1"
    if "deepseek" in low and ("v4" in low or model_type.startswith("deepseek")):
        return "deepseek-v4.1"
    if "nemotron" in low and model_type == "nemotron_h":
        return "nemotron-h"
    if "nemotron" in low:
        return "nemotron-super"
    if "distill-llama" in low or "distill_llama" in low:
        return "deepseek-r1-llama"
    if model_type == "llama" or "llama" in low:
        return "llama"
    if model_type == "gpt_oss" or "gpt-oss" in low or "gpt_oss" in low:
        return "gpt-oss"
    if "dspark" in low:
        return "ergo-draft"
    if model_type == "ergo" or low.split("/")[-1].startswith("ergo"):
        return "ergo"
    if model_type.startswith("gemma4"):
        return "gemma4"
    if "gemma" in low or model_type.startswith("gemma"):
        return "gemma3"
    if model_type == "glm5_next" or "glm-5" in low or "glm5" in low:
        return "glm"
    if "glm" in low:
        return "glm"
    if "minicpm" in low or model_type.startswith("minicpm"):
        return "minicpm"
    if "granite" in low:
        return "granite"
    if "paddleocr" in low or "paddle" in low:
        return "paddleocr"
    if "muse-spark" in low or "816b" in low:
        return "muse-spark"
    if "muse" in low:
        return "muse"
    if model_type == "flint" or "flint" in low:
        return "flint"
    if "seed-oss" in low or "seed_oss" in low:
        return "seed-oss"
    if "apertus" in low:
        return "apertus"
    if "holo" in low or "hrr-gpt2" in low or low.endswith("gpt2"):
        return "holo"
    if "bge" in low:
        return "embedding"
    if "lumine" in low:
        return "lumine"
    if "flung" in low:
        return "flung"
    if "cadence" in low:
        return "cadence"
    if "prelude" in low:
        return "prelude"
    if "unlimited-svg" in low:
        return "unlimited-svg"
    if "lecore-303" in low or low.endswith("303m-rerun"):
        return "lecore-small"
    if model_type:
        return model_type.replace("_", "-")
    return "unknown"
