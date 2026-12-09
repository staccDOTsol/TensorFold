"""Minimal GGUF v3 reader and writer. Tensor payloads stay on disk until a caller reads them."""

import struct
from pathlib import Path

from .errors import UnsupportedDtype
from .ggml_types import tensor_nbytes, type_name

MAGIC = 0x46554747
VERSION = 3
DEFAULT_ALIGN = 32

T_UINT8, T_INT8, T_UINT16, T_INT16, T_UINT32, T_INT32 = range(6)
T_FLOAT32, T_BOOL, T_STRING, T_ARRAY, T_UINT64, T_INT64, T_FLOAT64 = range(6, 13)
_SCALAR = {
    T_UINT8: "<B", T_INT8: "<b", T_UINT16: "<H", T_INT16: "<h", T_UINT32: "<I", T_INT32: "<i",
    T_FLOAT32: "<f", T_BOOL: "<?", T_UINT64: "<Q", T_INT64: "<q", T_FLOAT64: "<d",
}


class TensorInfo:
    """One GGUF tensor's logical shape, type, and payload location. `offset` is from the data blob."""

    def __init__(self, name, shape, ggml_type, offset, nbytes):
        self.name = name
        self.shape = shape
        self.ggml_type = ggml_type
        self.offset = offset
        self.nbytes = nbytes

    @property
    def n_elements(self):
        """Product of the logical float shape."""
        n = 1
        for dim in self.shape:
            n *= dim
        return n


class GGUFFile:
    """Parsed header. `data_offset` is the absolute file position of tensor byte 0."""

    def __init__(self, path, metadata, tensors, data_offset, alignment):
        self.path = Path(path)
        self.metadata = metadata
        self.tensors = tensors
        self.data_offset = data_offset
        self.alignment = alignment

    def tensor(self, name):
        """The named tensor, or KeyError."""
        for info in self.tensors:
            if info.name == name:
                return info
        raise KeyError(name)

    def read_tensor(self, info, handle=None):
        """Raw quantized bytes of one tensor. Pass an open binary handle to reuse the fd."""
        own = handle is None
        handle = open(self.path, "rb") if own else handle
        try:
            handle.seek(self.data_offset + info.offset)
            blob = handle.read(info.nbytes)
        finally:
            if own:
                handle.close()
        if len(blob) != info.nbytes:
            raise UnsupportedDtype(f"{info.name}: short GGUF read, got {len(blob)} of {info.nbytes} bytes")
        return blob


class _Cursor:
    """Sequential reader that records how many bytes have been consumed."""

    def __init__(self, handle):
        self.handle = handle
        self.at = 0

    def read(self, n):
        blob = self.handle.read(n)
        if len(blob) != n:
            raise UnsupportedDtype("truncated GGUF")
        self.at += n
        return blob

    def unpack(self, fmt):
        return struct.unpack(fmt, self.read(struct.calcsize(fmt)))


def _pad(n, alignment):
    return (alignment - (n % alignment)) % alignment


def _read_string(cur):
    (n,) = cur.unpack("<Q")
    return cur.read(n).decode("utf-8")


def _read_value(cur, kind):
    if kind == T_STRING:
        return _read_string(cur)
    if kind == T_ARRAY:
        (elem,) = cur.unpack("<I")
        (count,) = cur.unpack("<Q")
        if elem == T_ARRAY:
            raise UnsupportedDtype("nested GGUF arrays are not read by this parser")
        return [_read_value(cur, elem) for _ in range(count)]
    if kind not in _SCALAR:
        raise UnsupportedDtype(f"GGUF value type {kind} is not read by this parser")
    return cur.unpack(_SCALAR[kind])[0]


def read_gguf(path):
    """Parse a GGUF v3 header. The tensor blob is not copied into memory."""
    path = Path(path)
    with open(path, "rb") as handle:
        cur = _Cursor(handle)
        magic, version, n_tensors, n_kv = cur.unpack("<IIQQ")
        if magic != MAGIC:
            raise UnsupportedDtype("file is not GGUF (bad magic)")
        if version != VERSION:
            raise UnsupportedDtype(f"GGUF version {version} is not supported; this parser reads version 3")
        metadata = {}
        for _ in range(n_kv):
            key = _read_string(cur)
            (kind,) = cur.unpack("<I")
            metadata[key] = _read_value(cur, kind)
        tensors = []
        for _ in range(n_tensors):
            name = _read_string(cur)
            (n_dims,) = cur.unpack("<I")
            dims = [cur.unpack("<Q")[0] for _dim in range(n_dims)]
            ggml_type = cur.unpack("<I")[0]
            offset = cur.unpack("<Q")[0]
            shape = tuple(reversed(dims))
            n_elements = 1
            for dim in shape:
                n_elements *= dim
            tensors.append(TensorInfo(name, shape, ggml_type, offset, tensor_nbytes(ggml_type, n_elements)))
        alignment = int(metadata.get("general.alignment", DEFAULT_ALIGN) or DEFAULT_ALIGN)
        data_offset = cur.at + _pad(cur.at, alignment)
    return GGUFFile(path, metadata, tensors, data_offset, alignment)


def _pack_string(text):
    raw = text.encode("utf-8")
    return struct.pack("<Q", len(raw)) + raw


def _pack_meta(value):
    if isinstance(value, str):
        return struct.pack("<I", T_STRING) + _pack_string(value)
    if isinstance(value, bool):
        return struct.pack("<I?", T_BOOL, value)
    if isinstance(value, float):
        return struct.pack("<If", T_FLOAT32, value)
    if isinstance(value, int):
        if 0 <= value <= 0xFFFFFFFF:
            return struct.pack("<II", T_UINT32, value)
        return struct.pack("<IQ", T_UINT64, value)
    if isinstance(value, (list, tuple)):
        if value and isinstance(value[0], str):
            body = struct.pack("<IQ", T_STRING, len(value)) + b"".join(_pack_string(item) for item in value)
        else:
            ints = list(value)
            body = struct.pack("<IQ", T_UINT32, len(ints))
            if ints:
                body += struct.pack("<" + "I" * len(ints), *ints)
        return struct.pack("<I", T_ARRAY) + body
    raise TypeError(f"cannot pack {type(value).__name__} into GGUF metadata")


def write_gguf(path, metadata, tensors):
    """Write version-3 GGUF. `tensors` is (name, shape, ggml_type, payload_bytes), in file order."""
    meta = dict(metadata)
    meta.setdefault("general.alignment", DEFAULT_ALIGN)
    parts = [struct.pack("<IIQQ", MAGIC, VERSION, len(tensors), len(meta))]
    for key, value in meta.items():
        parts.append(_pack_string(str(key)))
        parts.append(_pack_meta(value))
    offset = 0
    payloads = []
    for name, shape, ggml_type, payload in tensors:
        n_elements = 1
        for dim in shape:
            n_elements *= dim
        expect = tensor_nbytes(ggml_type, n_elements)
        if len(payload) != expect:
            raise UnsupportedDtype(f"{name}: payload is {len(payload)} bytes, {type_name(ggml_type)} wants {expect}")
        parts.append(_pack_string(name))
        dims = list(reversed(shape))
        parts.append(struct.pack("<I", len(dims)))
        if dims:
            parts.append(struct.pack("<" + "Q" * len(dims), *dims))
        parts.append(struct.pack("<IQ", ggml_type, offset))
        payloads.append(payload)
        offset += len(payload)
    blob = b"".join(parts)
    alignment = int(meta["general.alignment"])
    blob += b"\x00" * _pad(len(blob), alignment)
    blob += b"".join(payloads)
    Path(path).write_bytes(blob)
