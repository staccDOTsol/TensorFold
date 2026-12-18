"""Bake SHA-256 into a dense quantized checkpoint and match hashlib."""

import json
import unittest
import urllib.request
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake_sha256 import TESTS, bake, circuit_bytes, digest_ok, load_circuit, sha256_circuit
import hashlib


class BakeSha256Test(unittest.TestCase):
    def test_circuit_bytes_match_hashlib(self):
        self.assertEqual(len(TESTS), 15)
        blob = circuit_bytes()
        self.assertTrue(digest_ok(blob))
        iv, k = load_circuit(blob)
        for sample in TESTS:
            self.assertEqual(sha256_circuit(iv, k, sample), hashlib.sha256(sample).digest())

    def _dense(self, root: Path, config: dict) -> None:
        (root / "config.json").write_text(json.dumps(config), encoding="utf-8")
        (root / "model.int8").write_bytes(b"q8-stub")

    def test_dense_checkpoint_keeps_in_weight(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._dense(root, {"model_type": "qwen3_5", "hidden_size": 64, "intermediate_size": 128})
            row = bake(root)["sha256"]
            self.assertEqual(row["kept"], "sidecar_native")
            self.assertTrue(row["base_ok"])
            self.assertTrue((root / "sha256-circuit.i16").is_file())
            self.assertEqual(bake(root)["qwork"]["kept"], "sidecar")

    def test_moe_checkpoint_stays_sidecar(self):
        import tempfile
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.q4_k").write_bytes(b"q4k-base")
            self._dense(root, {
                "model_type": "qwen4_moe",
                "text_config": {
                    "hidden_size": 2048,
                    "num_hidden_layers": 40,
                    "n_routed_experts": 256,
                    "num_experts_per_tok": 8,
                    "moe_intermediate_size": 512,
                },
            })
            manifest = bake(root)
            row = manifest["sha256"]
            self.assertEqual(row["kept"], "in_weight")
            self.assertTrue(row["base_ok"])
            self.assertEqual(row["layers"], 5)
            self.assertEqual(row["experts"], 8)
            self.assertEqual(len(row["tests"]), 15)
            self.assertIn("model.layers.0.mlp.experts.0.sha256", json.loads((root / "circuit-layers.json").read_text())["weight_map"])
            self.assertEqual((root / "model.q4_k").read_bytes(), b"q4k-base")

    def test_fetched_qwen35_0_8b_config(self):
        import tempfile
        url = "https://huggingface.co/Qwen/Qwen3.5-0.8B/raw/main/config.json"
        try:
            with urllib.request.urlopen(url, timeout=20) as response:
                config = json.loads(response.read().decode())
        except Exception as exc:
            self.skipTest(f"Qwen3.5-0.8B config was not fetched: {exc}")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            self._dense(root, config)
            row = bake(root)["sha256"]
            self.assertEqual(row["kept"], "sidecar_native")
            self.assertTrue(row["base_ok"])
            blob = (root / "sha256-circuit.i16").read_bytes()
            self.assertTrue(digest_ok(blob))


if __name__ == "__main__":
    unittest.main()
