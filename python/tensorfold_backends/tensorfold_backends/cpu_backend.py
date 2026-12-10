"""CPU GGUF backend. Same KV cache and weight cache as MPS, with float16 when float32 would swap."""

from .mps_backend import MpsBackend


class CpuBackend(MpsBackend):
    """Registered as `cpu`. Always available, and it never allocates an MPS tensor."""

    name = "cpu"

    def __init__(self):
        self.name = "cpu"

    def available(self):
        """The host decoder does not need a GPU."""
        return True

    def load(self, model, *, device="cpu", **kwargs):
        """Force the NumPy path even if the caller passed another device."""
        return super().load(model, device="cpu", **kwargs)
