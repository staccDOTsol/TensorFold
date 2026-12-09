"""Kernel names a CUDA or HIP build would launch, and what this Apple path does instead."""

from .errors import BackendUnavailable, FullPrecisionRefused, UnsupportedDtype

# Dtype tokens that MPS cannot run. The name is enough; no kernel is built.
_REFUSED_TOKENS = ("fp8", "float8", "mxfp8", "mxfp4", "nvfp4")

# Custom matmul and MoE kernel names. Each one runs as ordinary PyTorch or NumPy.
_FALLBACK = {
    "cuda_wmma": "matmul",
    "hip_wmma": "matmul",
    "fused_moe": "moe",
    "fused_moe_cuda": "moe",
    "fused_moe_hip": "moe",
    "rms_norm": "rms_norm",
    "rope": "rope",
    "swiglu": "swiglu",
    "gqa": "gqa",
    "moe": "moe",
    "matmul": "matmul",
}


def refuse_dtype(name):
    """Raise UnsupportedDtype or FullPrecisionRefused from a dtype or kernel name."""
    text = str(name).lower()
    if any(token in text for token in _REFUSED_TOKENS):
        raise UnsupportedDtype(f"{name} is not supported on MPS; FP8, MXFP, and NVFP weights are refused")
    if "bfloat16" in text or text in {"bf16", "torch.bfloat16"}:
        raise FullPrecisionRefused("BF16 compute is refused; quantized weights run in float16")


def mps_available():
    """True only when torch was built with a usable MPS backend. Never raises."""
    try:
        import torch
    except ImportError:
        return False
    backend = getattr(torch.backends, "mps", None)
    return bool(backend is not None and backend.is_available())


def dispatch(name, *args, device="cpu", **kwargs):
    """Run `name` as a pure fallback. FP8 and MX/NV float kernels raise. MPS raises when the device is absent."""
    refuse_dtype(name)
    key = _FALLBACK.get(str(name).lower())
    if key is None:
        raise UnsupportedDtype(f"{name} has no pure PyTorch fallback on this backend")
    if device == "mps" and not mps_available():
        raise BackendUnavailable("MPS is not available on this machine")
    if device == "mps":
        from . import torch_ops
        return torch_ops.run(key, *args, device="mps", **kwargs)
    try:
        from . import torch_ops
        if device in ("cuda", "hip") and torch_ops.torch_ready():
            return torch_ops.run(key, *args, device="cpu", **kwargs)
    except ImportError:
        pass
    from . import dense
    return dense.run(key, *args, **kwargs)
