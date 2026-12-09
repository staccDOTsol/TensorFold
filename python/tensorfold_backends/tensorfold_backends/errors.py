"""Errors raised by the quantized Apple Silicon backends."""


class BackendError(Exception):
    """Base error for the MLX and MPS backends."""


class BackendUnavailable(BackendError):
    """mlx, mlx-lm, torch, or MPS is not usable on this machine."""


class FullPrecisionRefused(BackendError):
    """Full-precision weights or BF16 compute were requested and refused."""


class UnsupportedDtype(BackendError):
    """The dtype, quant mode, or GGUF type cannot run on this backend."""


class MemoryFitError(BackendError):
    """The resident set does not fit the stated unified-memory budget."""
