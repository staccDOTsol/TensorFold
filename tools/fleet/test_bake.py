"""Dispatch for tools/fleet/bake.py."""

import json
import tempfile
import unittest
from pathlib import Path

import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bake import bake, shape_of


class BakeDispatchTest(unittest.TestCase):
    def test_shape(self):
        self.assertEqual(shape_of({"hidden_size": 1024, "intermediate_size": 3584}), "dense")
        self.assertEqual(shape_of({"text_config": {"hidden_size": 1024, "intermediate_size": 3584}}), "dense")
        self.assertEqual(shape_of({"num_experts": 256, "hidden_size": 2048, "moe_intermediate_size": 512}), "moe")
        self.assertEqual(shape_of({"n_routed_experts": 256, "hidden_size": 2048}), "moe")

    def test_dense_without_weights_is_not_in_weight(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            out = Path(tmp) / "out"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({"hidden_size": 1024, "intermediate_size": 3584, "model_type": "qwen3_5"}), encoding="utf-8")
            args = type("A", (), {"no_anti_sink": True, "no_tools": True, "llama_convert": None, "llama_quantize": None, "llama_hash": None, "llama_cli": None, "base_gguf": None})()
            manifest = bake(root, out, args)
            self.assertEqual(manifest["sha256"]["kept"], "sidecar")
            self.assertIn("no safetensors", manifest["sha256"]["reason"])

    def test_moe_writes_manifest_in_out(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "src"
            out = Path(tmp) / "out"
            root.mkdir()
            (root / "config.json").write_text(json.dumps({
                "model_type": "qwen4_moe", "hidden_size": 2048, "num_hidden_layers": 40,
                "n_routed_experts": 256, "num_experts_per_tok": 8, "moe_intermediate_size": 512,
            }), encoding="utf-8")
            (root / "model.q4_k").write_bytes(b"q4k-base")
            args = type("A", (), {})()
            manifest = bake(root, out, args)
            self.assertEqual(manifest["sha256"]["kept"], "in_weight")
            self.assertTrue((out / "circuit-layers.bin").is_file())
            self.assertEqual((root / "model.q4_k").read_bytes(), b"q4k-base")
            self.assertFalse((root / "qwencoin-circuits.json").exists())


if __name__ == "__main__":
    unittest.main()
