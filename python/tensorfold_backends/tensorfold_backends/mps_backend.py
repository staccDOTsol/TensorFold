"""PyTorch MPS backend. GGUF K-quants are dequantized once to resident fp16. FP8 and BF16 are refused."""

from pathlib import Path

import numpy as np

from . import dense
from .errors import BackendUnavailable, MemoryFitError, UnsupportedDtype
from .gguf_dequant import dequantize_tensor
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
        """Header-only GGUF inspect. Resident size is every weight in fp16 (or fp32 on CPU) plus KV."""
        path = _gguf_path(model)
        gguf = read_gguf(path)
        from .ggml_types import refuse_storage
        names = {info.name: info for info in gguf.tensors}
        shape = dense.shape_from_tensors(set(names), gguf.metadata)
        weight_bytes = 0
        for info in gguf.tensors:
            if not info.name.endswith(".weight"):
                continue
            refuse_storage(info.ggml_type, len(info.shape), info.name)
            weight_bytes += info.n_elements * bytes_per
        _fill_shape(shape, names)
        kv = kv_bytes(shape.layers, shape.kv_heads, shape.head_dim, context, bytes_per=bytes_per)
        resident = weight_bytes + kv
        file_bytes = path.stat().st_size
        fit = assess(resident, budget=budget, kv=kv, file_bytes=file_bytes, label=path.name)
        fit.messages.append(
            f"dequantized weights are {weight_bytes} bytes and stay resident; "
            f"the GGUF file is {file_bytes} bytes"
        )
        return {
            "backend": self.name,
            "model": str(path),
            "strategy": "resident",
            "fit": fit,
            "shape": shape,
            "gguf": gguf,
            "weight_bytes": weight_bytes,
            "kv_bytes": kv,
            "full_bytes": resident,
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
        try:
            loaded.materialize()
        except Exception:
            loaded.close()
            raise
        return loaded

    def generate(self, loaded, token_ids, max_tokens=16):
        """Greedy token ids from the resident weights and a KV cache."""
        if loaded.device == "mps":
            from .torch_ops import greedy_mps
            ids = greedy_mps(loaded.weights, loaded.shape, token_ids, max_tokens)
        else:
            ids = dense.greedy(loaded.get, loaded.shape, token_ids, max_tokens)
        return {"token_ids": ids, "backend": self.name, "device": loaded.device, "strategy": loaded.strategy}


class _Loaded:
    """Weights dequantized once. MPS keeps float16 on device and drops the host array."""

    def __init__(self, report, device):
        self.report = report
        self.shape = report["shape"]
        self.strategy = report["strategy"]
        self.device = device
        self.path = Path(report["model"])
        self._gguf = report["gguf"]
        self._handle = open(self.path, "rb")
        self.weights = {}
        self.reads = 0

    def materialize(self):
        """Read each weight once. On MPS the only copy that remains is float16 on device."""
        for info in self._gguf.tensors:
            if info.name.endswith(".weight"):
                self._read(info)
        self._handle.close()

    def _read(self, info):
        raw = self._gguf.read_tensor(info, self._handle)
        host = np.ascontiguousarray(dequantize_tensor(info, raw), dtype=np.float32)
        self.reads += 1
        if self.device == "mps":
            import torch
            self.weights[info.name] = torch.tensor(host, device="mps", dtype=torch.float16)
            del host
            return
        self.weights[info.name] = host

    def get(self, name):
        """The resident weight. A missing name was not in the GGUF."""
        return self.weights[name]

    def close(self):
        """Release the file if materialize did not already close it."""
        if not self._handle.closed:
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


def require_loaded(loaded):
    """Raise when the inspect step refused the resident set."""
    return require_fit(loaded.report["fit"])
