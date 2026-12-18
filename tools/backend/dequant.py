"""On-the-fly decode of the quantized formats ROCm and the CPU fallback share.

The numbers match zig/src/server/device/dequant.zig. gfx1151 does not run FP8 or
MXFP4 in hardware. Lecore VQ needs the caller's codebook; none is invented here.
Full-precision weights are not decoded.
"""

from __future__ import annotations

import math
import struct

_E2M1 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)
_IQ4NL = (-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113)


def e4m3(code: int) -> float:
    code &= 0xFF
    e = (code >> 3) & 15
    m = code & 7
    if e == 15 and m == 7:
        return math.nan if code & 0x80 == 0 else -math.nan
    if e == 0:
        v = m * 2.0**-9
    else:
        v = (8 + m) * 2.0 ** (e - 10)
    return -v if code & 0x80 else v


def e2m1(code: int) -> float:
    v = _E2M1[code & 7]
    return -v if code & 8 else v


def ue8m0(byte: int) -> float:
    if byte == 255:
        return math.nan
    return math.ldexp(1.0, byte - 127)


def mxfp4(block: bytes) -> list[float]:
    if len(block) < 17:
        raise ValueError("MXFP4 block is 17 bytes")
    scale = ue8m0(block[0])
    out = [0.0] * 32
    for i in range(16):
        byte = block[1 + i]
        out[i] = scale * e2m1(byte & 15)
        out[16 + i] = scale * e2m1(byte >> 4)
    return out


def _f16(data: bytes) -> float:
    return struct.unpack_from("<e", data)[0]


def q8_0(block: bytes) -> list[float]:
    if len(block) < 34:
        raise ValueError("Q8_0 block is 34 bytes")
    d = _f16(block)
    return [d * struct.unpack_from("<b", block, 2 + i)[0] for i in range(32)]


def iq4_nl(block: bytes) -> list[float]:
    if len(block) < 18:
        raise ValueError("IQ4_NL block is 18 bytes")
    d = _f16(block)
    out = [0.0] * 32
    for i in range(16):
        byte = block[2 + i]
        out[i] = d * _IQ4NL[byte & 15]
        out[16 + i] = d * _IQ4NL[byte >> 4]
    return out


def q4k(block: bytes) -> list[float]:
    if len(block) < 144:
        raise ValueError("Q4_K block is 144 bytes")
    d = _f16(block)
    m = _f16(block[2:])
    q = block[4:16]
    scales = [0.0] * 8
    biases = [0.0] * 8
    for grp in range(4):
        scales[grp] = d * (q[grp] & 63)
        biases[grp] = -m * (q[grp + 4] & 63)
    for grp in range(4, 8):
        s = (q[grp + 4] & 15) | ((q[grp - 4] >> 6) << 4)
        mn = (q[grp + 4] >> 4) | ((q[grp] >> 6) << 4)
        scales[grp] = d * s
        biases[grp] = -m * mn
    out = [0.0] * 256
    for chunk in range(4):
        qs = block[16 + chunk * 32 : 16 + chunk * 32 + 32]
        lo, hi = 2 * chunk, 2 * chunk + 1
        for i, byte in enumerate(qs):
            out[chunk * 64 + i] = scales[lo] * (byte & 0xF) + biases[lo]
            out[chunk * 64 + 32 + i] = scales[hi] * (byte >> 4) + biases[hi]
    return out


def lecore_vq(index: int, bits: int, codebook: list[float]) -> float:
    if bits < 10 or bits > 13:
        raise ValueError("lecore VQ bits are 10, 11, 12 or 13")
    n = 1 << bits
    if len(codebook) < n:
        raise ValueError("lecore VQ needs the checkpoint's codebook")
    if index < 0 or index >= n:
        raise ValueError("lecore VQ index is outside the codebook")
    return codebook[index]
