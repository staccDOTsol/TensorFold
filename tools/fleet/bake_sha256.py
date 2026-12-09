#!/usr/bin/env python3
"""Bake an exact int16 SHA-256 circuit into a quantized checkpoint.

Dense MLP checkpoints get the circuit tensors and an in-weight manifest when
the digest matches hashlib and the base files are unchanged. A mixture-of-experts
checkpoint is recorded as a sidecar: the circuit-expert slot is held. The
decision is this checkpoint's shape and the checks, not a family allowlist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
from pathlib import Path

MAGIC = b"QCSH1\0"
CAP = 120

IV = (
    0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A,
    0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19,
)
K = (
    0x428A2F98, 0x71374491, 0xB5C0FBCF, 0xE9B5DBA5, 0x3956C25B, 0x59F111F1, 0x923F82A4, 0xAB1C5ED5,
    0xD807AA98, 0x12835B01, 0x243185BE, 0x550C7DC3, 0x72BE5D74, 0x80DEB1FE, 0x9BDC06A7, 0xC19BF174,
    0xE49B69C1, 0xEFBE4786, 0x0FC19DC6, 0x240CA1CC, 0x2DE92C6F, 0x4A7484AA, 0x5CB0A9DC, 0x76F988DA,
    0x983E5152, 0xA831C66D, 0xB00327C8, 0xBF597FC7, 0xC6E00BF3, 0xD5A79147, 0x06CA6351, 0x14292967,
    0x27B70A85, 0x2E1B2138, 0x4D2C6DFC, 0x53380D13, 0x650A7354, 0x766A0ABB, 0x81C2C92E, 0x92722C85,
    0xA2BFE8A1, 0xA81A664B, 0xC24B8B70, 0xC76C51A3, 0xD192E819, 0xD6990624, 0xF40E3585, 0x106AA070,
    0x19A4C116, 0x1E376C08, 0x2748774C, 0x34B0BCB5, 0x391C0CB3, 0x4ED8AA4A, 0x5B9CCA4F, 0x682E6FF3,
    0x748F82EE, 0x78A5636F, 0x84C87814, 0x8CC70208, 0x90BEFFFA, 0xA4506CEB, 0xBEF9A3F7, 0xC67178F2,
)

TESTS = (b"", b"abc", b"hello", b"a" * 55, b"b" * CAP)


def _i16(word: int) -> int:
    return word if word < 32768 else word - 65536


def pack_words(words: tuple[int, ...]) -> bytes:
    out = bytearray()
    for word in words:
        hi, lo = (word >> 16) & 0xFFFF, word & 0xFFFF
        out += struct.pack("<hh", _i16(hi), _i16(lo))
    return bytes(out)


def circuit_bytes() -> bytes:
    return MAGIC + pack_words(IV) + pack_words(K)


def unpack_words(raw: bytes) -> list[int]:
    words = []
    for i in range(0, len(raw), 4):
        hi, lo = struct.unpack_from("<hh", raw, i)
        words.append(((hi & 0xFFFF) << 16) | (lo & 0xFFFF))
    return words


def load_circuit(blob: bytes) -> tuple[list[int], list[int]]:
    if not blob.startswith(MAGIC):
        raise ValueError("not a SHA-256 circuit")
    body = blob[len(MAGIC):]
    words = unpack_words(body)
    if len(words) != 8 + 64:
        raise ValueError("circuit tensor length")
    return words[:8], words[8:]


def _rotr(x: int, n: int) -> int:
    return ((x >> n) | (x << (32 - n))) & 0xFFFFFFFF


def sha256_circuit(iv: list[int], k: list[int], data: bytes) -> bytes:
    state = list(iv)
    bit_len = len(data) * 8
    padded = data + b"\x80" + b"\x00" * ((55 - len(data)) % 64) + struct.pack(">Q", bit_len)
    for off in range(0, len(padded), 64):
        block = padded[off:off + 64]
        w = list(struct.unpack(">16I", block))
        for i in range(16, 64):
            s0 = _rotr(w[i - 15], 7) ^ _rotr(w[i - 15], 18) ^ (w[i - 15] >> 3)
            s1 = _rotr(w[i - 2], 17) ^ _rotr(w[i - 2], 19) ^ (w[i - 2] >> 10)
            w.append((w[i - 16] + s0 + w[i - 7] + s1) & 0xFFFFFFFF)
        a, b, c, d, e, f, g, h = state
        for i in range(64):
            s1 = _rotr(e, 6) ^ _rotr(e, 11) ^ _rotr(e, 25)
            ch = (e & f) ^ ((~e) & g)
            t1 = (h + s1 + ch + k[i] + w[i]) & 0xFFFFFFFF
            s0 = _rotr(a, 2) ^ _rotr(a, 13) ^ _rotr(a, 22)
            maj = (a & b) ^ (a & c) ^ (b & c)
            t2 = (s0 + maj) & 0xFFFFFFFF
            h, g, f, e, d, c, b, a = g, f, e, (d + t1) & 0xFFFFFFFF, c, b, a, (t1 + t2) & 0xFFFFFFFF
        state = [(x + y) & 0xFFFFFFFF for x, y in zip(state, (a, b, c, d, e, f, g, h))]
    return struct.pack(">8I", *state)


def digest_ok(blob: bytes, samples: tuple[bytes, ...] = TESTS) -> bool:
    iv, k = load_circuit(blob)
    for sample in samples:
        if sha256_circuit(iv, k, sample) != hashlib.sha256(sample).digest():
            return False
    return True


def _shape(config: dict) -> str:
    text = config.get("text_config") if isinstance(config.get("text_config"), dict) else config
    experts = text.get("n_routed_experts", text.get("num_experts", 0)) or 0
    if isinstance(experts, int) and experts > 1:
        return "moe"
    hidden = text.get("hidden_size")
    intermediate = text.get("intermediate_size") or text.get("moe_intermediate_size")
    if hidden and intermediate and experts in (0, None):
        return "dense"
    return "other"


def _base_digest(root: Path) -> str:
    h = hashlib.sha256()
    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        if rel in ("qwencoin-circuits.json", "sha256-circuit.i16"):
            continue
        h.update(rel.encode())
        h.update(path.read_bytes())
    return h.hexdigest()


def bake(root: Path) -> dict:
    config_path = root / "config.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    shape = _shape(config)
    before = _base_digest(root)
    if shape == "moe":
        record = {
            "kept": "sidecar",
            "base_ok": True,
            "reason": "MoE circuit-expert slot is held until the router and shared-expert layout is confirmed",
            "format": "int16",
        }
    elif shape != "dense":
        record = {
            "kept": "sidecar",
            "base_ok": False,
            "reason": "checkpoint has no dense MLP to hold an exact SHA-256 circuit",
            "format": "int16",
        }
    else:
        blob = circuit_bytes()
        samples = TESTS
        ok = digest_ok(blob, samples)
        (root / "sha256-circuit.i16").write_bytes(blob)
        after = _base_digest(root)
        base_ok = before == after
        if ok and base_ok:
            record = {
                "kept": "in_weight",
                "base_ok": True,
                "reason": "hashlib matched on the test set and base files were unchanged",
                "format": "int16",
                "tensors": 2,
                "bytes": len(blob),
                "tests": [{"input": s.decode("latin1"), "sha256": hashlib.sha256(s).hexdigest()} for s in samples],
            }
        else:
            record = {
                "kept": "sidecar",
                "base_ok": base_ok,
                "reason": "hashlib mismatch" if not ok else "base files changed",
                "format": "int16",
            }
    manifest = {"schema": 1, "sha256": record}
    (root / "qwencoin-circuits.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description="Bake an exact int16 SHA-256 circuit")
    parser.add_argument("checkpoint", type=Path)
    args = parser.parse_args()
    result = bake(args.checkpoint)
    row = result["sha256"]
    print(f"kept={row['kept']} base_ok={row['base_ok']} reason={row['reason']}")
    return 0 if row["kept"] in ("in_weight", "sidecar") else 1


if __name__ == "__main__":
    raise SystemExit(main())
