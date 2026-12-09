"""Quantized GGUF bytes stay resident. A matmul dequantizes one tensor, then drops it."""

import numpy as np

from .gguf_dequant import dequantize_tensor


class WeightStore:
    """File-sized quant payload. `get` returns a temporary float matrix and does not keep it."""

    def __init__(self, gguf, handle, device):
        self.gguf = gguf
        self.handle = handle
        self.device = device
        self.raw = {}
        self.reads = 0
        self._info = {info.name: info for info in gguf.tensors if info.name.endswith(".weight")}

    def materialize(self):
        """Read each quantized payload once. Nothing here is expanded to float16."""
        for name, info in self._info.items():
            self.raw[name] = self.gguf.read_tensor(info, self.handle)
            self.reads += 1

    def get(self, name):
        """Dequantize `name` for this matmul. The result is not stored."""
        info = self._info[name]
        host = np.ascontiguousarray(dequantize_tensor(info, self.raw[name]))
        if self.device != "mps":
            return host
        import torch
        tensor = torch.tensor(host, device="mps", dtype=torch.float16)
        del host
        return tensor

    def quant_bytes(self):
        """Bytes of the quantized payloads, which is the resident weight set."""
        return sum(len(blob) for blob in self.raw.values()) if self.raw else sum(
            info.nbytes for info in self._info.values()
        )

    def __len__(self):
        return len(self._info)

    def __getitem__(self, name):
        return self.get(name)
