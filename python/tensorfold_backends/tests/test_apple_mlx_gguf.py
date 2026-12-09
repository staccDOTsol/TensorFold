"""MLX GGUF repack and decode, and the MPS device dequant. Repack checks need only numpy; the rest skip without mlx/torch."""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

try:
    import numpy as np
except ImportError:
    np = None
try:
    import mlx.core as mx
except ImportError:
    mx = None
try:
    import torch
except ImportError:
    torch = None


def _random_blocks(ggml_type, n, seed=0):
    """Random but finite blocks: every float16 field is a small positive scale."""
    from tensorfold_backends.ggml_types import Q4_0, Q4_1, Q4_K, Q5_K, Q6_K, Q8_0, TYPE_SIZE
    rng = np.random.default_rng(seed)
    size = TYPE_SIZE[ggml_type][1]
    blocks = rng.integers(0, 256, size=(n, size), dtype=np.uint8)
    def put(lo):
        blocks[:, lo:lo + 2] = (rng.uniform(1e-3, 2e-2, size=n).astype("<f2")).view(np.uint8).reshape(n, 2)
    fields = {Q8_0: (0,), Q4_0: (0,), Q4_1: (0, 2), Q4_K: (0, 2), Q5_K: (0, 2), Q6_K: (208,)}
    for lo in fields[ggml_type]:
        put(lo)
    return blocks


@unittest.skipUnless(np is not None, "numpy is not installed")
class RepackTests(unittest.TestCase):
    def test_affine_repack_reproduces_the_gguf_dequant_exactly(self):
        from tensorfold_backends.ggml_types import Q4_0, Q4_1, Q4_K, Q5_K, Q8_0
        from tensorfold_backends.gguf_dequant import _DEQUANT
        from tensorfold_backends.mlx_gguf import repack_blocks
        for kind in (Q8_0, Q4_0, Q4_1, Q4_K, Q5_K):
            blocks = _random_blocks(kind, 64, seed=kind)
            want = _DEQUANT[kind](blocks.copy())
            q, scale, bias = repack_blocks(kind, blocks)
            n, width = q.shape
            got = (q.reshape(n, width // 32, 32).astype(np.float64) * scale.reshape(n, -1, 1)
                   + bias.reshape(n, -1, 1)).reshape(n, width)
            self.assertTrue(np.allclose(got, want, rtol=1e-6, atol=1e-7), msg=kind)

    def test_pack_bits_is_a_little_endian_bitstream(self):
        from tensorfold_backends.mlx_gguf import pack_bits
        q = np.array([[1, 2, 3, 4, 5, 6, 7, 8] * 4], dtype=np.uint8)
        words = pack_bits(q, 4)
        self.assertEqual(words.shape, (1, 4))
        self.assertEqual(int(words[0, 0]), 0x87654321)


@unittest.skipUnless(np is not None and mx is not None, "mlx is not installed")
class MlxTests(unittest.TestCase):
    def test_pack_bits_matches_mlx_dequantize(self):
        from tensorfold_backends.mlx_gguf import pack_bits
        rng = np.random.default_rng(1)
        for bits in (4, 5, 8):
            q = rng.integers(0, 2 ** bits, size=(4, 64)).astype(np.uint8)
            ones = mx.ones((4, 2), dtype=mx.float32)
            got = np.array(mx.dequantize(mx.array(pack_bits(q, bits)), ones, mx.zeros_like(ones), group_size=32, bits=bits))
            self.assertTrue(np.array_equal(got, q.astype(np.float32)), msg=bits)

    def test_q6_k_expand_and_metal_matvec_match_numpy(self):
        from tensorfold_backends.ggml_types import Q6_K
        from tensorfold_backends.gguf_dequant import dequant_q6_k
        from tensorfold_backends.mlx_gguf import MlxGGUF, _q6k_expand, _q6k_parts
        rows, cols = 6, 512
        blocks = _random_blocks(Q6_K, rows * cols // 256, seed=3)
        want = dequant_q6_k(blocks.copy()).reshape(rows, cols)
        parts = [mx.array(np.ascontiguousarray(p)) for p in _q6k_parts(blocks, rows, cols)]
        got = np.array(_q6k_expand(mx, *parts))
        self.assertTrue(np.allclose(got, want, rtol=1e-6, atol=1e-6))
        x = np.random.default_rng(4).normal(size=(1, cols)).astype(np.float32)
        holder = MlxGGUF.__new__(MlxGGUF)
        holder.mx, holder.dtype = mx, mx.float32
        from tensorfold_backends.mlx_gguf import _Q6K_MATVEC
        holder._q6k_kernel = mx.fast.metal_kernel(name="t_q6k", input_names=["ql", "qh", "sc", "d", "x"],
                                                  output_names=["out"], source=_Q6K_MATVEC)
        y = np.array(holder._q6k_matvec(mx.array(x), *parts))
        self.assertTrue(np.allclose(y, x @ want.T, rtol=1e-4, atol=1e-4))

    def test_tiny_qwen3_matches_the_numpy_decoder(self):
        from tensorfold_backends.dense import forward
        from tensorfold_backends.mlx_gguf import MlxGGUF
        from test_apple_gguf import TinyQwenTests
        helper = TinyQwenTests()
        with tempfile.TemporaryDirectory() as directory:
            path, plain = helper._write(directory, helper._weights())
            model = MlxGGUF(path, dtype="float32", context=16)
            tokens = [1, 3, 5, 2]
            want = forward(plain.get, model.shape, np.asarray(tokens))
            got = np.array(model.forward(tokens))
            self.assertTrue(np.allclose(got, want, rtol=1e-3, atol=2e-3), msg=float(np.abs(got - want).max()))
            out = model.greedy(tokens[:2], 3)
            self.assertEqual(out["ids"][0], int(np.argmax(want[1])))
            self.assertEqual(dict(model.kinds), {"vector": 11, "Q8_0->mlx8": 16})


@unittest.skipUnless(np is not None and torch is not None, "torch is not installed")
class TorchDequantTests(unittest.TestCase):
    def test_device_dequant_matches_numpy(self):
        from tensorfold_backends.ggml_types import Q4_0, Q4_K, Q5_K, Q6_K, Q8_0
        from tensorfold_backends.gguf_dequant import _DEQUANT
        from tensorfold_backends.torch_dequant import dequant
        device = "mps" if torch.backends.mps.is_available() else "cpu"
        for kind in (Q8_0, Q4_0, Q4_K, Q5_K, Q6_K):
            blocks = _random_blocks(kind, 32, seed=10 + kind)
            want = _DEQUANT[kind](blocks.copy())
            got = dequant(torch, kind, torch.from_numpy(blocks.copy()).to(device)).cpu().numpy()
            self.assertTrue(np.allclose(got, want, rtol=1e-6, atol=1e-6), msg=kind)


if __name__ == "__main__":
    unittest.main()
