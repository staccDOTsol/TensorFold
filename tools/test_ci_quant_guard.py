"""The publish guard rejects full-precision files and an empty manifest uploads nothing."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from hf_publish import guard, load_manifest, publish, rejection_reason

ROOT = Path(__file__).resolve().parents[1]


class GuardTests(unittest.TestCase):
    def test_allowed_quantized_names(self):
        for name in (
            "model-Q4_K_M.gguf",
            "model-Q8_0.gguf",
            "model-IQ4_NL.gguf",
            "deepseek-lecore-vq11cal.gguf",
            "weights/lecore-vq10.bin",
            "README.md",
            "publish/cards/model.md",
        ):
            self.assertIsNone(rejection_reason(name), name)

    def test_full_precision_and_unknown_names_are_rejected(self):
        for name in (
            "model.safetensors",
            "weights.SAFETENSORS",
            "mmproj-BF16.gguf",
            "model-fp16.gguf",
            "model-fp32.bin",
            "model-f16.gguf",
            "model-F32.gguf",
            "random.bin",
            "weights.pt",
            "../secret.gguf",
        ):
            self.assertIsNotNone(rejection_reason(name), name)

    def test_one_bad_file_rejects_the_batch(self):
        with self.assertRaises(ValueError):
            guard(["model-Q4_K_M.gguf", "model.safetensors"])

    def test_checked_in_manifest_is_empty(self):
        models = load_manifest(ROOT / "publish" / "manifest.yaml")
        self.assertEqual(models, [])

    def test_unset_token_skips_without_uploading(self):
        os.environ.pop("HF_TOKEN", None)
        code = publish(ROOT / "publish" / "manifest.yaml", ROOT)
        self.assertEqual(code, 0)

    def test_manifest_with_a_safetensors_file_fails_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "model.safetensors").write_bytes(b"not-weights")
            manifest = root / "manifest.yaml"
            manifest.write_text(
                "namespace: staccs\nmodels:\n- repo: example\n  files:\n  - model.safetensors\n",
                encoding="utf-8",
            )
            os.environ["HF_TOKEN"] = "test-token-not-real"
            try:
                with self.assertRaises(ValueError):
                    publish(manifest, root)
            finally:
                os.environ.pop("HF_TOKEN", None)


if __name__ == "__main__":
    unittest.main()
