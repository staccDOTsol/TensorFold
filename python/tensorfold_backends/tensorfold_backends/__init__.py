"""Quantized MLX and MPS backends. This package is not the Zig server."""

from .errors import BackendError, BackendUnavailable, FullPrecisionRefused, MemoryFitError, UnsupportedDtype
from .registry import available, get, names

__all__ = [
    "BackendError",
    "BackendUnavailable",
    "FullPrecisionRefused",
    "MemoryFitError",
    "UnsupportedDtype",
    "available",
    "get",
    "names",
]
