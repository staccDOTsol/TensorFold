"""Quantized GGUF bytes stay resident. A matmul dequantizes one tensor, then drops it.

On MPS the packed blocks live on the GPU and are expanded there (torch_dequant); norms are small device vectors.
`resident="fp16"` instead expands every matrix once at load, for speed when the float16 copy fits.
"""

import numpy as np

from .ggml_types import F16, F32, TYPE_SIZE
from .gguf_dequant import dequantize_tensor


class WeightStore:
    """File-sized quant payload. `get` returns a temporary float matrix and does not keep it."""

    def __init__(self, gguf, handle, device, resident="packed"):
        if resident not in ("packed", "fp16"):
            raise ValueError(f"resident must be packed or fp16, not {resident}")
        self.gguf = gguf
        self.handle = handle
        self.device = device
        self.resident = resident
        self.raw = {}
        self.dev = {}
        self.reads = 0
        self._info = {info.name: info for info in gguf.tensors if info.name.endswith(".weight")}

    def materialize(self):
        """Read each quantized payload once. Packed mode expands nothing to float16."""
        for name, info in self._info.items():
            raw = self.gguf.read_tensor(info, self.handle)
            self.raw[name] = raw
            self.reads += 1
            if self.device == "mps":
                self._to_device(name, info, raw)

    def _to_device(self, name, info, raw):
        import torch
        from .torch_dequant import GPU_TYPES
        if len(info.shape) == 1 or info.ggml_type in (F32, F16):
            self.dev[name] = torch.tensor(dequantize_tensor(info, raw), device="mps", dtype=torch.float16)
        elif info.ggml_type in GPU_TYPES:
            size = TYPE_SIZE[info.ggml_type][1]
            blocks = torch.frombuffer(bytearray(raw), dtype=torch.uint8).reshape(-1, size).to("mps")
            if self.resident == "fp16":
                self.dev[name] = self._expand(info, blocks)
            else:
                self.dev[name] = blocks
        else:
            return
        self.raw[name] = b""  # the device copy is the resident one

    def _expand(self, info, blocks):
        import torch
        from .torch_dequant import dequant
        return dequant(torch, info.ggml_type, blocks).to(torch.float16).reshape(tuple(info.shape))

    def get(self, name):
        """Dequantize `name` for this matmul. The result is not stored."""
        info = self._info[name]
        if self.device == "mps" and name in self.dev:
            held = self.dev[name]
            if held.dtype == self._torch().uint8:
                return self._expand(info, held)
            return held
        host = np.ascontiguousarray(dequantize_tensor(info, self.raw[name]))
        if self.device != "mps":
            return host
        import torch
        tensor = torch.tensor(host, device="mps", dtype=torch.float16)
        del host
        return tensor

    def rows(self, name, ids):
        """Rows `ids` of a matrix (the embedding lookup) without expanding the whole table."""
        info = self._info[name]
        if self.device == "mps" and name in self.dev:
            held = self.dev[name]
            torch = self._torch()
            if held.dtype != torch.uint8:
                return held[ids]
            per_row = held.shape[0] // int(info.shape[0])
            picked = held.reshape(int(info.shape[0]), per_row, -1)[ids].reshape(-1, held.shape[1])
            from .torch_dequant import dequant
            return dequant(torch, info.ggml_type, picked).to(torch.float16).reshape(len(ids), -1)
        table = self.get(name)
        return table[ids]

    @staticmethod
    def _torch():
        import torch
        return torch

    def quant_bytes(self):
        """Bytes of the quantized payloads, which is the resident weight set."""
        if self.dev or self.raw:
            host = sum(len(blob) for blob in self.raw.values())
            device = sum(t.numel() * t.element_size() for t in self.dev.values())
            return host + device
        return sum(info.nbytes for info in self._info.values())

    def __len__(self):
        return len(self._info)

    def __getitem__(self, name):
        return self.get(name)
