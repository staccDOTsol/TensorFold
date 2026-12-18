"""GGUF block dequant on a torch device (MPS). Same arithmetic as gguf_dequant, so packed bytes can live on the GPU."""

from .ggml_types import Q4_0, Q4_K, Q5_K, Q6_K, Q8_0

GPU_TYPES = (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K)


def _f16(torch, blocks, lo):
    return blocks[:, lo:lo + 2].contiguous().view(torch.float16).float()


def _k_scales(torch, blocks):
    n = blocks.shape[0]
    s = blocks[:, 4:16].reshape(n, 3, 4)
    low, mins, mixed = s[:, 0], s[:, 1], s[:, 2]
    sc = torch.cat([low & 0x3F, (mixed & 0x0F) | ((low >> 2) & 0x30)], dim=1).float()
    mn = torch.cat([mins & 0x3F, (mixed >> 4) | ((mins >> 2) & 0x30)], dim=1).float()
    return sc, mn


def _nibbles(torch, qs, chunks):
    n = qs.shape[0]
    qs = qs.reshape(n, chunks, 1, 32)
    return torch.cat([qs & 0x0F, qs >> 4], dim=2).reshape(n, chunks * 64)


def dequant(torch, ggml_type, blocks):
    """uint8 blocks (n, block_bytes) on any device -> float32 (n, block_elements) on that device."""
    n = blocks.shape[0]
    if ggml_type == Q8_0:
        return blocks[:, 2:].contiguous().view(torch.int8).float() * _f16(torch, blocks, 0)
    if ggml_type == Q4_0:
        qs = blocks[:, 2:18]
        q = torch.cat([qs & 0x0F, qs >> 4], dim=1).float() - 8.0
        return q * _f16(torch, blocks, 0)
    if ggml_type in (Q4_K, Q5_K):
        d = _f16(torch, blocks, 0).reshape(n, 1, 1)
        dmin = _f16(torch, blocks, 2).reshape(n, 1, 1)
        sc, mn = _k_scales(torch, blocks)
        if ggml_type == Q4_K:
            q = _nibbles(torch, blocks[:, 16:144], 4).reshape(n, 8, 32)
        else:
            low = _nibbles(torch, blocks[:, 48:176], 4).reshape(n, 8, 32)
            shifts = torch.arange(8, device=blocks.device, dtype=torch.uint8).reshape(1, 8, 1)
            qh = (blocks[:, 16:48].reshape(n, 1, 32) >> shifts) & 1
            q = low | (qh << 4)
        return (d * sc.reshape(n, 8, 1) * q.float() - dmin * mn.reshape(n, 8, 1)).reshape(n, 256)
    if ggml_type == Q6_K:
        dev = blocks.device
        ql = blocks[:, :128].reshape(n, 2, 1, 64) >> torch.tensor([0, 4], device=dev, dtype=torch.uint8).reshape(1, 1, 2, 1)
        lo = (ql & 0x0F).reshape(n, 8, 32)
        qh = blocks[:, 128:192].reshape(n, 2, 1, 32) >> torch.tensor([0, 2, 4, 6], device=dev, dtype=torch.uint8).reshape(1, 1, 4, 1)
        hi = (qh & 0x03).reshape(n, 8, 32)
        q = (lo.to(torch.int16) | (hi.to(torch.int16) << 4)) - 32
        sc = blocks[:, 192:208].contiguous().view(torch.int8).float()
        scale = _f16(torch, blocks, 208) * sc
        return (scale.reshape(n, 16, 1) * q.reshape(n, 16, 16).float()).reshape(n, 256)
    raise ValueError(f"ggml type {ggml_type} has no device dequant")
