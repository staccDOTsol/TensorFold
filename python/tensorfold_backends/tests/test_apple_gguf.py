"""GGUF dequant and a tiny Q8_0 Qwen3 decode. Skips when numpy is not installed."""

import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

try:
    import numpy as np
except ImportError:
    np = None


def _f16(value):
    return np.array([value], dtype=np.float16).tobytes()


@unittest.skipUnless(np is not None, "numpy is not installed")
class DequantTests(unittest.TestCase):
    def test_q8_0_and_q4_0_roundtrip_a_constant(self):
        from tensorfold_backends.ggml_types import Q4_0, Q8_0
        from tensorfold_backends.gguf_dequant import dequantize, quantize_q4_0, quantize_q8_0
        ones = np.ones(32, dtype=np.float32)
        for quantize, ggml_type in ((quantize_q8_0, Q8_0), (quantize_q4_0, Q4_0)):
            raw, shape = quantize(ones)
            got = dequantize(ggml_type, raw, 32, 1, "row")
            self.assertEqual(got.shape, (32,))
            self.assertTrue(np.allclose(got, ones, atol=1e-3), msg=ggml_type)
            self.assertEqual(shape, (32,))

    def test_q4_k_nibble_and_scale_positions(self):
        from tensorfold_backends.ggml_types import Q4_K
        from tensorfold_backends.gguf_dequant import dequantize
        block = bytearray(144)
        block[0:2] = _f16(1.0)
        block[2:4] = _f16(0.0)
        block[4:8] = bytes([1, 1, 1, 1])
        block[16:144] = bytes([0x12]) * 128
        got = dequantize(Q4_K, bytes(block), 256, 1, "q4k")
        self.assertTrue(np.all(got[:32] == 2))
        self.assertTrue(np.all(got[32:64] == 1))
        self.assertEqual(int(np.count_nonzero(got == 2)), 64)
        self.assertEqual(int(np.count_nonzero(got == 1)), 64)
        self.assertEqual(int(np.count_nonzero(got == 0)), 128)

    def test_q2_k_first_group_uses_the_first_scale(self):
        from tensorfold_backends.ggml_types import Q2_K
        from tensorfold_backends.gguf_dequant import dequantize
        block = bytearray(84)
        block[0] = 0x10
        block[80:82] = _f16(1.0)
        block[82:84] = _f16(2.0)
        got = dequantize(Q2_K, bytes(block), 256, 1, "q2k")
        self.assertTrue(np.all(got[:16] == -2))
        self.assertTrue(np.all(got[16:] == 0))

    def test_q6_k_zero_quants_are_minus_32(self):
        from tensorfold_backends.ggml_types import Q6_K
        from tensorfold_backends.gguf_dequant import dequantize
        block = bytearray(210)
        block[192:208] = bytes([1]) * 16
        block[208:210] = _f16(1.0)
        got = dequantize(Q6_K, bytes(block), 256, 1, "q6k")
        self.assertTrue(np.all(got == -32))

    def test_full_precision_matrix_and_bf16_are_refused(self):
        from tensorfold_backends.errors import FullPrecisionRefused, UnsupportedDtype
        from tensorfold_backends.ggml_types import BF16, F32
        from tensorfold_backends.gguf_dequant import dequantize
        raw = np.ones(4, dtype=np.float32).tobytes()
        with self.assertRaises(FullPrecisionRefused):
            dequantize(F32, raw, 4, 2, "weight")
        with self.assertRaises(FullPrecisionRefused) as bf16:
            dequantize(BF16, b"\x00\x00" * 4, 4, 1, "weight")
        self.assertIn("BF16", str(bf16.exception))
        with self.assertRaises(UnsupportedDtype) as iq:
            dequantize(20, b"", 0, 2, "weight")
        self.assertIn("IQ4_NL", str(iq.exception))
        got = dequantize(F32, raw, 4, 1, "norm")
        self.assertTrue(np.allclose(got, np.ones(4)))


@unittest.skipUnless(np is not None, "numpy is not installed")
class TinyQwenTests(unittest.TestCase):
    def _weights(self):
        rng = np.random.default_rng(7)
        def matrix(out, inn):
            return (rng.normal(size=(out, inn)) * 0.05).astype(np.float32)
        weights = {
            "token_embd.weight": matrix(8, 32),
            "output.weight": matrix(8, 32),
            "output_norm.weight": np.ones(32, dtype=np.float32),
        }
        for layer in (0, 1):
            prefix = f"blk.{layer}."
            weights[prefix + "attn_norm.weight"] = np.ones(32, dtype=np.float32)
            weights[prefix + "ffn_norm.weight"] = np.ones(32, dtype=np.float32)
            weights[prefix + "attn_q_norm.weight"] = np.ones(8, dtype=np.float32)
            weights[prefix + "attn_k_norm.weight"] = np.ones(8, dtype=np.float32)
            weights[prefix + "attn_q.weight"] = matrix(32, 32)
            weights[prefix + "attn_k.weight"] = matrix(16, 32)
            weights[prefix + "attn_v.weight"] = matrix(16, 32)
            weights[prefix + "attn_output.weight"] = matrix(32, 32)
            weights[prefix + "ffn_gate.weight"] = matrix(64, 32)
            weights[prefix + "ffn_up.weight"] = matrix(64, 32)
            weights[prefix + "ffn_down.weight"] = matrix(32, 64)
        return weights

    def _write(self, directory, weights):
        from tensorfold_backends.ggml_types import F32, Q8_0
        from tensorfold_backends.gguf_dequant import quantize_q8_0
        from tensorfold_backends.gguf_file import write_gguf
        meta = {
            "general.architecture": "qwen3",
            "general.alignment": 32,
            "general.name": "tiny-qwen3",
            "qwen3.attention.head_count": 4,
            "qwen3.attention.head_count_kv": 2,
            "qwen3.attention.key_length": 8,
            "qwen3.attention.layer_norm_rms_epsilon": 1e-6,
            "qwen3.rope.freq_base": 10000.0,
            "qwen3.block_count": 2,
        }
        tensors = []
        plain = {}
        for name, value in weights.items():
            if value.ndim == 1:
                tensors.append((name, tuple(value.shape), F32, value.astype("<f4").tobytes()))
                plain[name] = value
            else:
                raw, shape = quantize_q8_0(value)
                tensors.append((name, shape, Q8_0, raw))
                from tensorfold_backends.gguf_dequant import dequantize
                plain[name] = dequantize(Q8_0, raw, int(np.prod(shape)), 2, name).reshape(shape)
        path = Path(directory) / "tiny.gguf"
        write_gguf(path, meta, tensors)
        return path, plain

    def test_resident_fit_and_kv_cache_match_full_prefill(self):
        from tensorfold_backends.dense import KVCache, forward, greedy, step
        from tensorfold_backends.errors import MemoryFitError
        from tensorfold_backends.mps_backend import MpsBackend
        weights = self._weights()
        with tempfile.TemporaryDirectory() as directory:
            path, plain = self._write(directory, weights)
            backend = MpsBackend()
            report = backend.inspect(path, context=4, budget=64 * 1024 ** 3, device="cpu")
            elems = sum(info.n_elements for info in report["gguf"].tensors if info.name.endswith(".weight"))
            self.assertEqual(report["strategy"], "quantized")
            self.assertLess(report["weight_bytes"], elems * 2)
            self.assertLessEqual(report["weight_bytes"], report["file_bytes"])
            self.assertEqual(
                report["fit"].resident,
                report["weight_bytes"] + report["scratch_bytes"] + report["kv_bytes"],
            )
            with self.assertRaises(MemoryFitError):
                backend.load(path, device="cpu", budget=1000)
            loaded = backend.load(path, device="cpu")
            try:
                self.assertEqual(loaded.reads, len(loaded.weights))
                tokens = np.array([1, 3, 5], dtype=np.int64)
                full = forward(plain.get, loaded.shape, tokens)
                cache = KVCache(loaded.shape)
                prefill = step(loaded.get, loaded.shape, tokens[:2], cache)
                nxt = step(loaded.get, loaded.shape, tokens[2:], cache)
                self.assertTrue(np.allclose(prefill, full[:2], atol=1e-5))
                self.assertTrue(np.allclose(nxt, full[2:], atol=1e-5))
                reads = loaded.reads
                ids = greedy(loaded.get, loaded.shape, tokens[:2], 2)
                self.assertEqual(loaded.reads, reads)
                self.assertEqual(len(ids), 4)
                prefill_logits = forward(plain.get, loaded.shape, tokens[:2])
                self.assertEqual(ids[2], int(np.argmax(prefill_logits[-1])))
                follow = forward(plain.get, loaded.shape, np.asarray(ids[:3], dtype=np.int64))
                self.assertEqual(ids[3], int(np.argmax(follow[-1])))
            finally:
                loaded.close()

    def test_gemma_architecture_is_refused(self):
        from tensorfold_backends.errors import UnsupportedDtype
        from tensorfold_backends.ggml_types import F32
        from tensorfold_backends.gguf_file import read_gguf, write_gguf
        from tensorfold_backends.mps_backend import MpsBackend
        norm = np.ones(4, dtype=np.float32).astype("<f4").tobytes()
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gemma.gguf"
            write_gguf(path, {"general.architecture": "gemma3", "general.alignment": 32}, [
                ("token_embd.weight", (1, 4), F32, np.ones(4, dtype=np.float32).tobytes()),
            ])
            parsed = read_gguf(path)
            self.assertEqual(parsed.metadata["general.architecture"], "gemma3")
            self.assertEqual(len(norm), 16)
            with self.assertRaises(UnsupportedDtype) as caught:
                MpsBackend().inspect(path)
            self.assertIn("gemma3", str(caught.exception))
            self.assertIn("MLX", str(caught.exception))

    def test_header_survives_a_string_array(self):
        from tensorfold_backends.ggml_types import F32
        from tensorfold_backends.gguf_file import read_gguf, write_gguf
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "meta.gguf"
            payload = np.ones(4, dtype=np.float32).tobytes()
            write_gguf(
                path,
                {"general.architecture": "qwen3", "general.alignment": 32, "tokenizer.ggml.tokens": ["a", "b"]},
                [("output_norm.weight", (4,), F32, payload)],
            )
            parsed = read_gguf(path)
            self.assertEqual(parsed.metadata["tokenizer.ggml.tokens"], ["a", "b"])
            self.assertEqual(parsed.tensors[0].shape, (4,))
            blob = parsed.read_tensor(parsed.tensors[0])
            self.assertEqual(blob, payload)
            self.assertEqual(struct.calcsize("<f"), 4)


if __name__ == "__main__":
    unittest.main()
