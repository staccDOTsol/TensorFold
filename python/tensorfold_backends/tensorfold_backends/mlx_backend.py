"""MLX backend for affine and lecore checkpoints, including Qwen4 SSD-PLE. Quantized weights only."""

import importlib.util
from pathlib import Path

from .catalog import owner_models
from .config_source import resolve_config, safetensor_bytes
from .errors import BackendError, BackendUnavailable, MemoryFitError
from .memory import DEFAULT_CONTEXT, M3_PRO_BYTES, assess, kv_bytes, require_fit
from .quant_map import choose_loader, parse_quantization, ssd_ple_block


class MlxBackend:
    """Load and generate with mlx-lm. Construction does not import mlx."""

    name = "mlx"

    def formats(self):
        """MLX affine and lecore maps, plus quantized GGUF read natively (mlx_gguf)."""
        return ("mlx-affine",) + GGUF_FORMATS

    def available(self):
        """True when both mlx and mlx-lm import. That is an Apple Silicon install."""
        try:
            import mlx.core  # noqa: F401
            import mlx_lm  # noqa: F401
        except ImportError:
            return False
        return True

    def inspect(self, model, *, context=DEFAULT_CONTEXT, budget=M3_PRO_BYTES, fetch=None):
        """Quant map, loader name, and a 36 GB fit. `fetch` overrides the Hugging Face config GET."""
        if _is_gguf(model):
            return _inspect_gguf(model, context, budget)
        config, directory, kind = resolve_config(model, fetch) if fetch else resolve_config(model)
        quant = parse_quantization(config)
        loader = choose_loader(config)
        ple = ssd_ple_block(config)
        weights = safetensor_bytes(directory)
        if weights <= 0:
            weights = _catalog_weight(str(model))
        kv = _kv_bytes(config, context)
        resident = (weights or 0) + kv
        label = str(model)
        if weights <= 0:
            fit = assess(0, budget=budget, kv=kv, label=label)
            fit.level = "unknown"
            fit.messages = [f"{label}: weight size is unknown until the safetensors are on disk"]
        else:
            fit = assess(resident, budget=budget, kv=kv, file_bytes=weights, label=label)
        if ple is not None:
            fit.messages.append("PLE table stays on SSD; pass trust_repo_code=True to run the repo's ssd_ple.py")
        return {
            "backend": self.name,
            "model": str(model),
            "kind": kind,
            "loader": loader,
            "lecore": quant.lecore,
            "bits": quant.bits,
            "group_size": quant.group_size,
            "mode": quant.mode,
            "histogram": quant.histogram,
            "embed_bits": quant.embed_bits(),
            "lm_head_bits": quant.lm_head_bits(),
            "ssd_ple": ple,
            "weight_bytes": weights,
            "kv_bytes": kv,
            "fit": fit,
            "directory": None if directory is None else str(directory),
            "config": config,
        }

    def load(self, model, *, trust_repo_code=False, context=DEFAULT_CONTEXT, budget=M3_PRO_BYTES,
             allow_oversubscribe=False, fetch=None, dtype="float16"):
        """Load quantized weights. SSD-PLE runs the repo file only after trust_repo_code=True."""
        report = self.inspect(model, context=context, budget=budget, fetch=fetch)
        if report["fit"].level == "refuse" and not allow_oversubscribe:
            raise MemoryFitError("; ".join(report["fit"].messages))
        if report["loader"] == "gguf":
            if not _mlx_core():
                raise BackendUnavailable("the MLX GGUF path needs mlx on Apple Silicon")
            from .mlx_gguf import MlxGGUF
            model = MlxGGUF(report["model"], dtype=dtype, context=context)
            return {"backend": self.name, "kind": "gguf", "model": model, "tokenizer": model.tokenizer, "report": report}
        if report["loader"] == "ssd_ple" and not trust_repo_code:
            raise BackendError(
                "Qwen4 SSD-PLE executes the repo's ssd_ple.py; pass trust_repo_code=True"
            )
        if not self.available():
            raise BackendUnavailable(
                "mlx backend needs mlx and mlx-lm on Apple Silicon; this machine has neither"
            )
        target = report["directory"] or report["model"]
        if report["loader"] == "ssd_ple":
            loaded, tokenizer = _load_ssd(target)
        else:
            import mlx_lm
            loaded, tokenizer = mlx_lm.load(str(target))
        return {"backend": self.name, "model": loaded, "tokenizer": tokenizer, "report": report}

    def generate(self, loaded, prompt, max_tokens=32, context=DEFAULT_CONTEXT, raw=False):
        """Greedy text from mlx_lm (MLX repos) or from the native GGUF decoder. mlx-lm 0.32 takes a sampler, not temp."""
        if loaded.get("kind") == "gguf":
            from .chat_template import apply_prompt
            tok = loaded["tokenizer"]
            ids = tok.encode(apply_prompt(tok, prompt, tok.template, raw=raw))
            out = loaded["model"].greedy(ids, max_tokens)
            return {"text": tok.decode(out["ids"]), "token_ids": out["ids"], "backend": self.name,
                    "decode_tps": out["decode_tps"], "prefill_tps": out["prefill_tps"]}
        import mlx_lm
        from mlx_lm.sample_utils import make_sampler
        from .chat_template import apply_prompt
        prompt = apply_prompt(loaded["tokenizer"], prompt, raw=raw)
        text = mlx_lm.generate(
            loaded["model"], loaded["tokenizer"], prompt=prompt, max_tokens=max_tokens,
            verbose=False, sampler=make_sampler(temp=0.0), max_kv_size=context,
        )
        return {"text": text, "backend": self.name}


GGUF_FORMATS = ("gguf-q4_0", "gguf-q4_1", "gguf-q4_k", "gguf-q5_k", "gguf-q6_k", "gguf-q8_0")


def _is_gguf(model):
    path = Path(str(model))
    return path.suffix == ".gguf" and path.is_file()


def _mlx_core():
    try:
        import mlx.core  # noqa: F401
    except ImportError:
        return False
    return True


def _inspect_gguf(model, context, budget):
    """Header-only fit: packed weights (MLX groups add about 1/8 for scale and bias) plus a float16 KV cache."""
    from . import dense
    from .gguf_file import read_gguf
    path = Path(str(model))
    gguf = read_gguf(path)
    names = {info.name for info in gguf.tensors}
    shape = dense.shape_from_tensors(names, gguf.metadata)
    weights = sum(info.nbytes for info in gguf.tensors)
    kv = kv_bytes(shape.layers, shape.kv_heads, shape.head_dim, context)
    resident = weights + weights // 8 + kv
    fit = assess(resident, budget=budget, kv=kv, file_bytes=path.stat().st_size, label=path.name)
    return {"backend": "mlx", "model": str(path), "kind": "gguf", "loader": "gguf", "weight_bytes": weights,
            "kv_bytes": kv, "fit": fit, "directory": None, "shape": shape}


def _catalog_weight(spec):
    for known in owner_models():
        if known.repo == spec and known.weight_bytes:
            return known.weight_bytes
    return 0


def _kv_bytes(config, context):
    text = config.get("text_config") or config
    layers = text.get("num_hidden_layers") or 0
    kv_heads = text.get("num_key_value_heads") or 0
    head_dim = text.get("head_dim") or 0
    kinds = text.get("layer_types")
    if kinds:
        layers = sum(1 for kind in kinds if kind == "full_attention")
    if not layers or not kv_heads or not head_dim:
        return 0
    return kv_bytes(int(layers), int(kv_heads), int(head_dim), int(context))


def _load_ssd(target):
    root = _local_repo(target)
    file = root / "ssd_ple.py"
    if not file.is_file():
        raise BackendError(f"{root} has no ssd_ple.py")
    spec = importlib.util.spec_from_file_location("tensorfold_owner_ssd_ple", file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model, tokenizer = module.load_ssd_ple_model(root)
    return model, tokenizer


def _local_repo(target):
    path = Path(target)
    if path.is_dir():
        return path
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise BackendUnavailable(
            "SSD-PLE load from a repo id needs huggingface_hub, or a local directory with ssd_ple.py"
        ) from exc
    return Path(snapshot_download(str(target)))


def require_loaded(loaded):
    """Touch the fit so a refused report cannot be ignored by a caller that skipped load()."""
    return require_fit(loaded["report"]["fit"])
