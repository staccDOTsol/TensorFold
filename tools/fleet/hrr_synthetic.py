#!/usr/bin/env python3
"""Plate HRR bind/unbind on synthetic vectors.

bind is irfft(rfft(a) * rfft(b)). unbind multiplies by the conjugate and does
not divide by the key magnitude, which is exact only for unitary atoms.
This is the algebra staccs/holo-llm-hrr-attention RESULTS.md attributes to
leCore. It does not load a checkpoint.
"""

import numpy as np


def main() -> None:
    rng = np.random.default_rng(0)
    dim = 512

    def spectrum(x):
        return np.fft.rfft(x)

    def bind(a, b):
        return np.fft.irfft(spectrum(a) * spectrum(b), n=dim)

    def unbind(memory, key):
        return np.fft.irfft(spectrum(memory) * np.conj(spectrum(key)), n=dim)

    def unitary(v):
        freq = spectrum(v)
        return np.fft.irfft(freq / (np.abs(freq) + 1e-12), n=dim)

    def cosine(a, b):
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))

    key = unitary(rng.standard_normal(dim))
    value = unitary(rng.standard_normal(dim))
    one = cosine(unbind(bind(key, value), key), value)
    gaussian_key = rng.standard_normal(dim)
    gaussian_value = rng.standard_normal(dim)
    gaussian = cosine(unbind(bind(gaussian_key, gaussian_value), gaussian_key), gaussian_value)
    pairs = []
    memory = np.zeros(dim)
    for _ in range(64):
        item_key = unitary(rng.standard_normal(dim))
        item_value = unitary(rng.standard_normal(dim))
        pairs.append((item_key, item_value))
        memory = memory + bind(item_key, item_value)
    bundled_64 = cosine(unbind(memory, pairs[0][0]), pairs[0][1])
    for _ in range(64, 4096):
        memory = memory + bind(unitary(rng.standard_normal(dim)), unitary(rng.standard_normal(dim)))
    bundled_4096 = cosine(unbind(memory, pairs[0][0]), pairs[0][1])
    print(f"unitary_T1 {one:.6f}")
    print(f"gaussian_T1 {gaussian:.4f}")
    print(f"bundle_64 {bundled_64:.4f}")
    print(f"bundle_4096 {bundled_4096:.4f}")
    if one < 0.999:
        raise SystemExit("unitary unbind lost the value")
    if bundled_4096 > 0.2:
        raise SystemExit("a long bundle still recalled; the capacity check has no teeth")


if __name__ == "__main__":
    main()
