"""Dequantise the GGUF types lecore K-quant files use, into float32. FP8 and BF16 never expand."""

import numpy as np

from .ggml_types import (
    F16, F32, Q2_K, Q3_K, Q4_0, Q4_1, Q4_K, Q5_0, Q5_1, Q5_K, Q6_K, Q8_0, TYPE_SIZE,
)
from .ggml_types import refuse_storage

QK_K = 256


def _f16(block_bytes):
    """Little-endian float16 column as float32, shape (n, 1)."""
    raw = np.ascontiguousarray(block_bytes)
    return np.frombuffer(raw.tobytes(), dtype="<f2").astype(np.float32).reshape(raw.shape[0], 1)


def _blocks(raw, ggml_type):
    _block, size = TYPE_SIZE[ggml_type]
    if len(raw) % size:
        raise ValueError(f"quant payload length {len(raw)} is not a multiple of {size}")
    return np.frombuffer(raw, dtype=np.uint8).reshape(-1, size).copy()


def quantize_q8_0(weights):
    """Pack float rows into Q8_0. The last dimension must be a multiple of 32."""
    array = np.ascontiguousarray(weights, dtype=np.float32)
    flat = array.reshape(-1, 32)
    peak = np.max(np.abs(flat), axis=1, keepdims=True)
    scale = peak / np.float32(127)
    inv = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    rounded = _round_away(flat * inv)
    qs = np.clip(rounded, -128, 127).astype(np.int8).view(np.uint8)
    d = scale.astype(np.float16).view(np.uint8).reshape(flat.shape[0], 2)
    return np.concatenate([d, qs], axis=1).reshape(-1).tobytes(), array.shape


def quantize_q4_0(weights):
    """Pack float rows into Q4_0. The last dimension must be a multiple of 32."""
    array = np.ascontiguousarray(weights, dtype=np.float32)
    flat = array.reshape(-1, 32)
    imax = np.abs(flat).argmax(axis=1, keepdims=True)
    peak = np.take_along_axis(flat, imax, axis=1)
    scale = peak / np.float32(-8)
    inv = np.divide(np.float32(1), scale, out=np.zeros_like(scale), where=scale != 0)
    qs = np.trunc(flat * inv + np.float32(8.5)).astype(np.int32)
    qs = np.clip(qs, 0, 15).astype(np.uint8)
    qs = qs.reshape(-1, 2, 16)
    packed = qs[:, 0, :] | (qs[:, 1, :] << np.uint8(4))
    d = scale.astype(np.float16).view(np.uint8).reshape(flat.shape[0], 2)
    return np.concatenate([d, packed], axis=1).reshape(-1).tobytes(), array.shape


def _round_away(values):
    sign = np.sign(values)
    absolute = np.abs(values)
    floored = np.floor(absolute)
    bumped = floored + np.floor(np.float32(2) * (absolute - floored))
    return sign * bumped


def dequant_q8_0(blocks):
    scale = _f16(blocks[:, :2])
    qs = blocks[:, 2:].view(np.int8).astype(np.float32)
    return qs * scale


def dequant_q4_0(blocks):
    n = blocks.shape[0]
    scale = _f16(blocks[:, :2])
    qs = blocks[:, 2:].reshape(n, 1, 1, 16)
    qs = qs >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    qs = (qs & np.uint8(0x0F)).reshape(n, 32).astype(np.int16) - 8
    return scale * qs.astype(np.float32)


def dequant_q4_1(blocks):
    n = blocks.shape[0]
    scale = _f16(blocks[:, :2])
    minimum = _f16(blocks[:, 2:4])
    qs = blocks[:, 4:].reshape(n, 1, 1, 16)
    qs = qs >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    qs = (qs & np.uint8(0x0F)).reshape(n, 32).astype(np.float32)
    return scale * qs + minimum


def dequant_q5_0(blocks):
    n = blocks.shape[0]
    scale = _f16(blocks[:, :2])
    qh = blocks[:, 2:6].copy().view(np.uint32).reshape(n, 1)
    ql = blocks[:, 6:]
    qh = (qh >> np.arange(32, dtype=np.uint32).reshape(1, 32)) & np.uint32(1)
    ql = ql.reshape(n, 1, 1, 16) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    ql = (ql & np.uint8(0x0F)).reshape(n, 32)
    qs = (ql | (qh.astype(np.uint8) << np.uint8(4))).astype(np.int16) - 16
    return scale * qs.astype(np.float32)


def dequant_q5_1(blocks):
    n = blocks.shape[0]
    scale = _f16(blocks[:, :2])
    minimum = _f16(blocks[:, 2:4])
    qh = blocks[:, 4:8].copy().view(np.uint32).reshape(n, 1)
    ql = blocks[:, 8:]
    qh = (qh >> np.arange(32, dtype=np.uint32).reshape(1, 32)) & np.uint32(1)
    ql = ql.reshape(n, 1, 1, 16) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    ql = (ql & np.uint8(0x0F)).reshape(n, 32)
    qs = (ql | (qh.astype(np.uint8) << np.uint8(4))).astype(np.float32)
    return scale * qs + minimum


def dequant_q2_k(blocks):
    n = blocks.shape[0]
    scales = blocks[:, :16]
    qs = blocks[:, 16:80]
    scale = _f16(blocks[:, 80:82])
    dmin = _f16(blocks[:, 82:84])
    dl = (scale * (scales & np.uint8(0x0F)).astype(np.float32)).reshape(n, 16, 1)
    ml = (dmin * (scales >> np.uint8(4)).astype(np.float32)).reshape(n, 16, 1)
    shift = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    unpacked = (qs.reshape(n, 2, 1, 32) >> shift) & np.uint8(3)
    unpacked = unpacked.reshape(n, 16, 16).astype(np.float32)
    return (dl * unpacked - ml).reshape(n, QK_K)


def dequant_q4_k(blocks):
    n = blocks.shape[0]
    scale = _f16(blocks[:, :2])
    dmin = _f16(blocks[:, 2:4])
    scales = blocks[:, 4:16].reshape(n, 3, 4)
    low, mins, mixed = np.split(scales, 3, axis=1)
    sc = np.concatenate([low & np.uint8(0x3F), (mixed & np.uint8(0x0F)) | ((low >> np.uint8(2)) & np.uint8(0x30))], axis=1)
    mn = np.concatenate([mins & np.uint8(0x3F), (mixed >> np.uint8(4)) | ((mins >> np.uint8(2)) & np.uint8(0x30))], axis=1)
    sc = sc.reshape(n, 8, 1).astype(np.float32)
    mn = mn.reshape(n, 8, 1).astype(np.float32)
    qs = blocks[:, 16:].reshape(n, 4, 1, 32)
    qs = (qs >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)) & np.uint8(0x0F)
    qs = qs.reshape(n, 8, 32).astype(np.float32)
    return (scale.reshape(n, 1, 1) * sc * qs - dmin.reshape(n, 1, 1) * mn).reshape(n, QK_K)


def dequant_q3_k(blocks):
    n = blocks.shape[0]
    hmask = blocks[:, :32]
    qs = blocks[:, 32:96]
    scales = blocks[:, 96:108]
    scale = _f16(blocks[:, 108:110])
    low = scales[:, :8]
    high = scales[:, 8:]
    lnib = np.empty((n, 16), dtype=np.uint8)
    lnib[:, :8] = low & np.uint8(0x0F)
    lnib[:, 8:] = low >> np.uint8(4)
    hnib = np.empty((n, 16), dtype=np.uint8)
    for index, shift in enumerate((0, 2, 4, 6)):
        hnib[:, index * 4:(index + 1) * 4] = (high >> np.uint8(shift)) & np.uint8(3)
    sc = ((lnib & np.uint8(0x0F)) | ((hnib & np.uint8(3)) << np.uint8(4))).astype(np.int16) - 32
    dl = (scale * sc.astype(np.float32)).reshape(n, 16, 1)
    shifts = np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    ql = (qs.reshape(n, 2, 1, 32) >> shifts) & np.uint8(3)
    qh = hmask.reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)
    ql = ql.reshape(n, 16, 16)
    qh = (qh & np.uint8(1)).reshape(n, 16, 16) ^ np.uint8(1)
    q = ql.astype(np.int16) - (qh.astype(np.int16) << 2)
    return (dl * q.astype(np.float32)).reshape(n, QK_K)


def dequant_q5_k(blocks):
    n = blocks.shape[0]
    scale = _f16(blocks[:, :2])
    dmin = _f16(blocks[:, 2:4])
    scales = blocks[:, 4:16].reshape(n, 3, 4)
    low, mins, mixed = np.split(scales, 3, axis=1)
    sc = np.concatenate([low & np.uint8(0x3F), (mixed & np.uint8(0x0F)) | ((low >> np.uint8(2)) & np.uint8(0x30))], axis=1)
    mn = np.concatenate([mins & np.uint8(0x3F), (mixed >> np.uint8(4)) | ((mins >> np.uint8(2)) & np.uint8(0x30))], axis=1)
    qh = blocks[:, 16:48]
    qs = blocks[:, 48:]
    sc = sc.reshape(n, 8, 1).astype(np.float32)
    mn = mn.reshape(n, 8, 1).astype(np.float32)
    ql = qs.reshape(n, 4, 1, 32) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    qh = qh.reshape(n, 1, 1, 32) >> np.arange(8, dtype=np.uint8).reshape(1, 1, 8, 1)
    ql = (ql & np.uint8(0x0F)).reshape(n, 8, 32)
    qh = (qh & np.uint8(1)).reshape(n, 8, 32)
    q = (ql | (qh << np.uint8(4))).astype(np.float32)
    return (scale.reshape(n, 1, 1) * sc * q - dmin.reshape(n, 1, 1) * mn).reshape(n, QK_K)


def dequant_q6_k(blocks):
    n = blocks.shape[0]
    ql = blocks[:, :128]
    qh = blocks[:, 128:192]
    scales = blocks[:, 192:208].copy().view(np.int8).astype(np.float32)
    scale = _f16(blocks[:, 208:210])
    dl = (scale * scales).reshape(n, 16, 1)
    ql = ql.reshape(n, 2, 1, 64) >> np.array([0, 4], dtype=np.uint8).reshape(1, 1, 2, 1)
    ql = (ql & np.uint8(0x0F)).reshape(n, 8, 32)
    qh = qh.reshape(n, 2, 1, 32) >> np.array([0, 2, 4, 6], dtype=np.uint8).reshape(1, 1, 4, 1)
    qh = (qh & np.uint8(3)).reshape(n, 8, 32)
    q = (ql.astype(np.int16) | (qh.astype(np.int16) << 4)) - 32
    q = q.reshape(n, 16, 16).astype(np.float32)
    return (dl * q).reshape(n, QK_K)


_DEQUANT = {
    Q8_0: dequant_q8_0, Q4_0: dequant_q4_0, Q4_1: dequant_q4_1, Q5_0: dequant_q5_0, Q5_1: dequant_q5_1,
    Q2_K: dequant_q2_k, Q3_K: dequant_q3_k, Q4_K: dequant_q4_k, Q5_K: dequant_q5_k, Q6_K: dequant_q6_k,
}


def dequantize(ggml_type, raw, n_elements, ndim, tensor_name):
    """Float32 vector of `n_elements`. Refuses BF16, FP8-style types, and full-precision matrices."""
    refuse_storage(ggml_type, ndim, tensor_name)
    if ggml_type == F32:
        return np.frombuffer(raw, dtype="<f4", count=n_elements).astype(np.float32, copy=True)
    if ggml_type == F16:
        return np.frombuffer(raw, dtype="<f2", count=n_elements).astype(np.float32, copy=True)
    blocks = _blocks(raw, ggml_type)
    values = _DEQUANT[ggml_type](blocks).reshape(-1)
    if values.size != n_elements:
        raise ValueError(f"{tensor_name}: dequant produced {values.size} values, shape wants {n_elements}")
    return values


def dequantize_tensor(info, raw):
    """Dequantise one TensorInfo's payload and restore its logical shape."""
    values = dequantize(info.ggml_type, raw, info.n_elements, len(info.shape), info.name)
    return values.reshape(info.shape)
