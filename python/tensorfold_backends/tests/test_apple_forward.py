"""CPU checks of the pure fallbacks. Skips when numpy is not installed."""

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
except ImportError:
    np = None


@unittest.skipUnless(np is not None, "numpy is not installed")
class FallbackTests(unittest.TestCase):
    def test_rope_is_identity_at_position_zero(self):
        from tensorfold_backends.dense import rope
        q = np.arange(2 * 4 * 8, dtype=np.float32).reshape(2, 4, 8)
        k = np.arange(2 * 2 * 8, dtype=np.float32).reshape(2, 2, 8) + 3
        q0, k0 = rope(q[:1], k[:1], np.array([0]), 10000.0)
        self.assertTrue(np.allclose(q0, q[:1]))
        self.assertTrue(np.allclose(k0, k[:1]))

    def test_causal_gqa_ignores_future_tokens(self):
        from tensorfold_backends.dense import gqa
        rng = np.random.default_rng(0)
        q = rng.normal(size=(3, 4, 8)).astype(np.float32)
        k = rng.normal(size=(3, 2, 8)).astype(np.float32)
        v = rng.normal(size=(3, 2, 8)).astype(np.float32)
        full = gqa(q, k, v)
        one = gqa(q[:1], k[:1], v[:1])
        self.assertTrue(np.allclose(full[0], one[0], atol=1e-5))

    def test_swiglu_matches_the_formula(self):
        from tensorfold_backends.dense import swiglu
        x = np.array([[0.5, -0.25]], dtype=np.float32)
        gate = np.array([[0.2, 0.1], [0.0, -0.3]], dtype=np.float32)
        up = np.array([[0.4, 0.2], [1.0, 0.0]], dtype=np.float32)
        down = np.eye(2, dtype=np.float32)
        got = swiglu(x, gate, up, down)
        g = x @ gate.T
        hidden = (g * (1 / (1 + np.exp(-g)))) * (x @ up.T)
        self.assertTrue(np.allclose(got, hidden @ down.T))

    def test_moe_top1_matches_that_expert(self):
        from tensorfold_backends.dense import moe
        x = np.array([[1.0, 0.0]], dtype=np.float32)
        gate = np.array([[0.0, 0.0], [5.0, 0.0]], dtype=np.float32)
        w1 = np.stack([np.eye(2, dtype=np.float32), 2 * np.eye(2, dtype=np.float32)])
        w2 = np.stack([np.eye(2, dtype=np.float32), np.eye(2, dtype=np.float32)])
        got = moe(x, gate, w1, w2, top_k=1)
        hidden = x @ w1[1].T
        hidden = hidden * (1 / (1 + np.exp(-hidden)))
        self.assertTrue(np.allclose(got, hidden @ w2[1].T))

    def test_hip_wmma_is_plain_matmul(self):
        from tensorfold_backends.kernels import dispatch
        a = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
        b = np.array([[1.0, 0.0], [1.0, 1.0]], dtype=np.float32)
        got = dispatch("hip_wmma", a, b, device="hip")
        self.assertTrue(np.allclose(got, a @ b))
        got = dispatch("cuda_wmma", a, b, device="cuda")
        self.assertTrue(np.allclose(got, a @ b))


if __name__ == "__main__":
    unittest.main()
