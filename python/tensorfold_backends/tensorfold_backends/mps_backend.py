"""PyTorch MPS backend. GGUF K-quants are dequantized per layer; FP8 and BF16 are refused."""

from pathlib import Path

from .errors import BackendUnavailable, MemoryFitError, UnsupportedDtype
from .gguf_file import read_gguf
from .kernels import mps_available
from .memory import DEFAULT_CONTEXT, M3_PRO_BYTES, assess, kv_bytes, require_fit


class MpsBackend:
    """Dequantise a bias-free qwen3/llama GGUF and decode it. Construction does not import torch."""

    name = "mps"

    def available(self):
        """True when this process can allocate an MPS tensor."""
        return mps_available()

    def inspect(self, model, *, context=DEFAULT_CONTEXT, budget=M3_PRO_BYTES, bytes_per=2):
        """Header-only GGUF inspect. `bytes_per` is 2 for FP16 on MPS and 4 for the CPU reference."""
        path = _gguf_path(model)
        gguf = read_gguf(path)
        from .ggml_types import refuse_storage
        from . import dense
        names = {info.name: info for info in gguf.tensors}
        shape = dense.shape_from_tensors(set(names), gguf.metadata)
        for info in gguf.tensors:
            if info.name.endswith(".weight"):
                refuse_storage(info.ggml_type, len(info.shape), info.name)
        _fill_shape(shape, names)
        hot, kv = _hot_bytes(names, shape, context, bytes_per)
        full = sum(info.n_elements for info in gguf.tensors) * bytes_per + kv
        file_bytes = path.stat().st_size
        fit = assess(hot, budget=budget, kv=kv, file_bytes=file_bytes, label=path.name)
        strategy = "materialize" if full <= budget - fit.reserve else "layerwise"
        if strategy == "layerwise":
            fit.messages.append(
                "full dequant does not fit; decode reads each layer from the GGUF as it runs"
            )
        return {
            "backend": self.name,
            "model": str(path),
            "strategy": strategy,
            "fit": fit,
            "shape": shape,
            "gguf": gguf,
            "hot_bytes": hot,
            "full_bytes": full,
            "file_bytes": file_bytes,
            "bytes_per": bytes_per,
        }

    def load(self, model, *, device=None, context=DEFAULT_CONTEXT, budget=M3_PRO_BYTES,
             allow_oversubscribe=False):
        """Open the GGUF. `device='mps'` requires torch MPS; `device='cpu'` stays on NumPy."""
        device = device or ("mps" if self.available() else "cpu")
        if device == "mps" and not self.available():
            raise BackendUnavailable("MPS is not available on this machine")
        if device not in ("cpu", "mps"):
            raise UnsupportedDtype(f"device {device} is not cpu or mps")
        bytes_per = 2 if device == "mps" else 4
        report = self.inspect(model, context=context, budget=budget, bytes_per=bytes_per)
        if report["fit"].level == "refuse" and not allow_oversubscribe:
            raise MemoryFitError("; ".join(report["fit"].messages))
        loaded = _Loaded(report, device)
        if report["strategy"] == "materialize":
            for info in report["gguf"].tensors:
                loaded.get(info.name)
        return loaded

    def generate(self, loaded, token_ids, max_tokens=16):
        """Greedy token ids. Text prompts belong on the MLX backend, which owns the tokenizer."""
        if loaded.device == "mps":
            from .torch_ops import greedy_mps
            ids = greedy_mps(loaded.get, loaded.shape, token_ids, max_tokens)
        else:
            from . import dense
            ids = dense.greedy(loaded.get, loaded.shape, token_ids, max_tokens)
        return {"token_ids": ids, "backend": self.name, "device": loaded.device, "strategy": loaded.strategy}


class _Loaded:
    """A GGUF whose tensors are dequantized on read. Layerwise mode does not keep a cache."""

    def __init__(self, report, device):
        self.report = report
        self.shape = report["shape"]
        self.strategy = report["strategy"]
        self.device = device
        self.path = Path(report["model"])
        self._gguf = report["gguf"]
        self._handle = open(self.path, "rb")
        self._cache = {} if self.strategy == "materialize" else None
        self.reads = 0

    def get(self, name):
        """Float32 array for `name`. Materialized loads cache it; layerwise loads read the file again."""
        if self._cache is not None and name in self._cache:
            return self._cache[name]
        info = self._gguf.tensor(name)
        raw = self._gguf.read_tensor(info, self._handle)
        import numpy as np
        from .gguf_dequant import dequantize_tensor
        array = dequantize_tensor(info, raw).astype(np.float32, copy=False)
        self.reads += 1
        if self._cache is not None:
            self._cache[name] = array
        return array

    def close(self):
        """Close the GGUF fd."""
        self._handle.close()


def _gguf_path(model):
    path = Path(model)
    if path.is_file() and path.suffix == ".gguf":
        return path
    if path.is_dir() or (isinstance(model, str) and "/" in model and not path.exists()):
        raise UnsupportedDtype(
            "MPS loads a GGUF and dequantizes it; MLX repos (lecore, SSD-PLE) go through the mlx backend"
        )
    raise UnsupportedDtype(f"{model} is not a .gguf file")


def _fill_shape(shape, names):
    embed = names["token_embd.weight"].shape
    shape.vocab = int(embed[0])
    shape.hidden = int(embed[1])
    shape.intermediate = int(names["blk.0.ffn_gate.weight"].shape[0])


def _hot_bytes(names, shape, context, bytes_per):
    def elems(name):
        return names[name].n_elements

    embed = elems("token_embd.weight") * bytes_per
    head = 0 if shape.tied else elems("output.weight") * bytes_per
    suffixes = (
        "attn_norm.weight", "attn_q.weight", "attn_k.weight", "attn_v.weight", "attn_output.weight",
        "ffn_norm.weight", "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight",
    )
    if shape.qk_norm:
        suffixes = suffixes + ("attn_q_norm.weight", "attn_k_norm.weight")
    layer = sum(elems(f"blk.0.{suffix}") for suffix in suffixes) * bytes_per
    kv = kv_bytes(shape.layers, shape.kv_heads, shape.head_dim, context, bytes_per=bytes_per)
    return embed + head + layer + kv, kv


def require_loaded(loaded):
    """Raise when the inspect step refused the resident set."""
    return require_fit(loaded.report["fit"])
