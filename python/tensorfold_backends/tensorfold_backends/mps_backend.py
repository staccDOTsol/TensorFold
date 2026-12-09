"""PyTorch MPS backend. GGUF blocks stay packed on the GPU and expand per matmul (or once, resident="fp16"). FP8 and BF16 are refused."""

from pathlib import Path

from .errors import BackendUnavailable, MemoryFitError, UnsupportedDtype
from .gguf_file import read_gguf
from .gguf_tokenizer import GGUFTokenizer
from .kernels import mps_available
from .chat_template import apply_prompt
from .memory import DEFAULT_CONTEXT, assess, kv_bytes, require_fit

GGUF_FORMATS = (
    "gguf-q2_k", "gguf-q3_k", "gguf-q4_k", "gguf-q4_0", "gguf-q5_k", "gguf-q6_k", "gguf-q8_0",
)


class MpsBackend:
    """Dequantise a bias-free qwen3/llama GGUF and decode it. Construction does not import torch."""

    name = "mps"

    def available(self):
        """True when this process can allocate an MPS tensor. The CPU subclass is always available."""
        if self.name == "cpu":
            return True
        return mps_available()

    def formats(self):
        """Quantized GGUF layouts this decoder expands. BF16 is not one of them."""
        return GGUF_FORMATS

    def inspect(self, model, *, context=DEFAULT_CONTEXT, budget=None, device=None):
        """Header-only inspect. Resident size is the packed weights, one matmul, and KV."""
        from .memory import machine_memory_bytes
        path = _gguf_path(model)
        from . import dense
        gguf = read_gguf(path)
        from .ggml_types import refuse_storage
        names = {info.name: info for info in gguf.tensors}
        shape = dense.shape_from_tensors(set(names), gguf.metadata)
        elems = 0
        for info in gguf.tensors:
            if not info.name.endswith(".weight"):
                continue
            refuse_storage(info.ggml_type, len(info.shape), info.name)
            elems += info.n_elements
        _fill_shape(shape, names)
        device = device or ("cpu" if self.name == "cpu" else "mps")
        budget = machine_memory_bytes() if budget is None else budget
        quant_bytes = sum(info.nbytes for info in gguf.tensors if info.name.endswith(".weight"))
        scratch = max((info.n_elements * 2 for info in gguf.tensors if info.name.endswith(".weight")), default=0)
        kv = kv_bytes(shape.layers, shape.kv_heads, shape.head_dim, context, bytes_per=2)
        resident = quant_bytes + scratch + kv
        file_bytes = path.stat().st_size
        fit = assess(resident, budget=budget, kv=kv, file_bytes=file_bytes, label=path.name)
        fit.messages.append(
            f"quantized weights are {quant_bytes} bytes and stay packed; "
            f"one matmul expands at most {scratch} bytes; float16 of every weight would be {elems * 2} bytes"
        )
        return {
            "backend": self.name,
            "model": str(path),
            "strategy": "quantized",
            "fit": fit,
            "shape": shape,
            "gguf": gguf,
            "weight_bytes": quant_bytes,
            "scratch_bytes": scratch,
            "kv_bytes": kv,
            "full_bytes": resident,
            "file_bytes": file_bytes,
            "elems": elems,
            "device": device,
        }

    def load(self, model, *, device=None, context=DEFAULT_CONTEXT, budget=None,
             allow_oversubscribe=False, resident="auto"):
        """Open the GGUF. CPU stays on NumPy; MPS requires an MPS device and stores float16."""
        device = device or ("cpu" if self.name == "cpu" else "mps")
        if device == "mps" and not mps_available():
            raise BackendUnavailable("MPS is not available on this machine")
        if device not in ("cpu", "mps"):
            raise UnsupportedDtype(f"device {device} is not cpu or mps")
        report = self.inspect(model, context=context, budget=budget, device=device)
        if report["full_bytes"] > report["fit"].budget and not allow_oversubscribe:
            raise MemoryFitError("; ".join(report["fit"].messages))
        if resident == "auto":
            # Packed blocks re-expand every matmul; a float16 copy decodes ~25x faster when it fits beside the KV.
            fp16 = report["elems"] * 2 + report["kv_bytes"]
            resident = "fp16" if device == "mps" and fp16 <= report["fit"].budget * 0.6 else "packed"
        loaded = _Loaded(report, device, resident)
        try:
            loaded.materialize()
        except Exception:
            loaded.close()
            raise
        return loaded

    def generate(self, loaded, token_ids=None, max_tokens=16, prompt=None, raw=False):
        """Greedy ids from quantized weights and a KV cache. A prompt uses the GGUF chat template."""
        if prompt is not None:
            prompt = apply_prompt(loaded.tokenizer, prompt, loaded.tokenizer.template, raw=raw)
            token_ids = loaded.tokenizer.encode(prompt)
        if not token_ids:
            raise UnsupportedDtype("generate needs a prompt or token ids")
        prompt_len = len(token_ids)
        if loaded.device == "mps":
            from .torch_ops import greedy_mps
            ids = greedy_mps(loaded.weights, loaded.shape, token_ids, max_tokens)
        else:
            from . import dense
            ids = dense.greedy(loaded.weights.get, loaded.shape, token_ids, max_tokens)
        text = ""
        if loaded.tokenizer.tokens:
            text = loaded.tokenizer.decode(ids[prompt_len:])
        return {
            "token_ids": ids, "text": text, "backend": self.name,
            "device": loaded.device, "strategy": loaded.strategy,
        }


class _Loaded:
    """GGUF session. `weights.get` is the dequant cache; `reads` counts disk dequants."""

    def __init__(self, report, device, resident="packed"):
        self.report = report
        self.shape = report["shape"]
        self.strategy = report["strategy"]
        self.device = device
        self.path = Path(report["model"])
        self._handle = open(self.path, "rb")
        self.resident = resident
        from .gguf_weights import WeightStore  # numpy is needed only once a GGUF is opened
        self.weights = WeightStore(report["gguf"], self._handle, device, resident)
        self.tokenizer = GGUFTokenizer(report["gguf"].metadata)

    @property
    def reads(self):
        """How many tensors have been dequantized from the file."""
        return self.weights.reads

    def materialize(self):
        """Fill the resident set, or pin embeddings and norms when only a layer cache fits."""
        self.weights.materialize()

    def get(self, name):
        """The cached weight."""
        return self.weights.get(name)

    def close(self):
        """Close the GGUF fd."""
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
