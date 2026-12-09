"""Backends a TensorFold process can run.

This is the plug-in point. MLX and MPS register themselves under those names;
this module ships ROCm and the quantized CPU fallback only. Selection of a
fleet repo belongs to the caller. Nothing here serves a full-precision checkpoint.

Preference, first that is registered and available: rocm, mlx, mps, cpu.
An explicit name overrides that order. A name that is not registered, or a
backend that is not available, is refused.
"""

from __future__ import annotations

from typing import Protocol

# Quantized formats the ROCm path decodes on the fly. gfx1151 has no FP8 or MXFP4 tensor cores.
QUANTIZED_FORMATS = (
    "fp8-e4m3",
    "mxfp4",
    "gguf-q4_k",
    "gguf-q8_0",
    "gguf-iq4_nl",
    "lecore-vq",
    "mlx-affine",
)

ORDER = ("rocm", "mlx", "mps", "cpu")
# Filled by the Apple backends. Do not implement them here.
RESERVED = ("mlx", "mps")


class Backend(Protocol):
    name: str

    def available(self) -> bool:
        """True when this process can run the backend."""

    def formats(self) -> tuple[str, ...]:
        """Quantized formats this backend accepts. BF16 is not one of them."""


class Registry:
    def __init__(self) -> None:
        self._backends: dict[str, Backend] = {}

    def register(self, backend: Backend) -> None:
        if backend.name not in ORDER:
            raise ValueError(f"unknown backend {backend.name!r}; choose from {ORDER}")
        self._backends[backend.name] = backend

    def get(self, name: str) -> Backend:
        try:
            return self._backends[name]
        except KeyError:
            raise KeyError(f"backend {name!r} is not registered") from None

    def resolve(self, override: str | None = None) -> Backend:
        if override is not None:
            backend = self.get(override)
            if not backend.available():
                raise RuntimeError(f"backend {override!r} is registered but not available")
            return backend
        for name in ORDER:
            backend = self._backends.get(name)
            if backend is not None and backend.available():
                return backend
        raise RuntimeError("no backend is available")


def default_registry() -> Registry:
    """ROCm when the HIP runtime is on this machine, and the CPU fallback always."""
    registry = Registry()
    registry.register(RocmBackend())
    registry.register(CpuBackend())
    return registry


class RocmBackend:
    name = "rocm"

    def available(self) -> bool:
        return _hip_runtime_present()

    def formats(self) -> tuple[str, ...]:
        return QUANTIZED_FORMATS


class CpuBackend:
    """Quantized decode on the host. `zig build native-cpu` serves mlx-q4g64 the same way."""

    name = "cpu"

    def available(self) -> bool:
        return True

    def formats(self) -> tuple[str, ...]:
        return QUANTIZED_FORMATS


def _hip_runtime_present() -> bool:
    import os
    import sys

    if sys.platform == "win32":
        root = os.environ.get("ROCM_PATH", r"C:\Program Files\AMD\ROCm\7.2")
        return os.path.isfile(os.path.join(root, "bin", "hipInfo.exe"))
    for path in (
        "/opt/rocm/lib/libamdhip64.so",
        "/opt/rocm/lib/libamdhip64.so.7",
        "/usr/lib/libamdhip64.so",
        "/usr/lib/x86_64-linux-gnu/libamdhip64.so",
    ):
        if os.path.isfile(path):
            return True
    return False
