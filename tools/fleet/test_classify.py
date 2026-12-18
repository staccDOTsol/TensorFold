"""Classification from mocked HF payloads and a local directory. No network."""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import classify as classify_mod
from classify import classify
from hf import source_from_api
from memory import GIB

ROOT = Path(__file__).resolve().parents[2]


def _src(**kwargs):
    base = {
        "repo": "staccs/example",
        "kind": "model",
        "config": None,
        "siblings": [],
        "safetensors": None,
        "gguf": None,
        "used_storage": None,
        "library": "",
        "tags": [],
        "card_text": "",
        "pipeline": "text-generation",
        "tier_note": "",
    }
    base.update(kwargs)
    return base


class ClassifyTests(unittest.TestCase):
    def test_bf16_safetensors_are_full_precision(self):
        profile = classify(_src(
            repo="staccs/Qwen3.6-35B-A3B-Qwencoin",
            config={"model_type": "qwen3_5_moe", "architectures": ["Qwen3_5MoeForConditionalGeneration"]},
            safetensors={"parameters": {"BF16": 35951822704}, "total": 35951822704},
            used_storage=77 * GIB,
            siblings=["model-00001-of-00026.safetensors", "config.json"],
        ))
        self.assertEqual(profile.family, "qwen3.6-moe")
        self.assertEqual(profile.engine, "qwen3_5_moe")
        self.assertEqual(profile.format, "bf16")
        self.assertTrue(profile.full_precision)
        self.assertFalse(profile.quantized)

    def test_mixed_repo_prefers_the_gguf_quant(self):
        profile = classify(_src(
            repo="staccs/Qwen3-4B-Instruct-2507-Qwencoin",
            config={"model_type": "qwen3"},
            safetensors={"parameters": {"BF16": 4022468096}, "total": 4022468096},
            gguf={"total": 4022468096, "architecture": "qwen3", "totalFileSize": 2497301792},
            siblings=["Qwen3-4B-Instruct-2507-Qwencoin-Q4_K_M.gguf", "model-00001-of-00003.safetensors"],
            used_storage=16 * GIB,
        ))
        self.assertEqual(profile.format, "gguf-q4_k_m")
        self.assertTrue(profile.quantized)
        self.assertFalse(profile.full_precision)
        self.assertEqual(profile.weight_bytes, 2497301792)
        self.assertIn("bf16", profile.formats)
        self.assertEqual(profile.family, "qwen3-dense")

    def test_hrr_overlay_is_not_the_config_fp8(self):
        payload = {
            "library_name": "transformers",
            "config": {"model_type": "deepseek_v4", "quantization_config": {"quant_method": "fp8"}},
            "gguf": {"chat_template": "ignored", "total": 1},
            "siblings": [{"rfilename": "lecore.json"}, {"rfilename": "config.json"}],
            "usedStorage": 4099524029,
            "tags": ["hrr", "holographic"],
        }
        source = source_from_api("staccs/lecore-deepseek-v4-flash-hrr", payload)
        self.assertNotIn("chat_template", source["gguf"])
        profile = classify(source)
        self.assertEqual(profile.format, "lecore-hrr")
        self.assertEqual(profile.family, "deepseek-v4.1")
        self.assertTrue(profile.quantized)

    def test_lecore_vq_and_inkling_iq4(self):
        vq = classify(_src(
            repo="staccs/DeepSeek-V4.1-Flash-1017-lecore-vq10sh12-GGUF",
            gguf={"architecture": "deepseek4", "total": 102247695722, "totalFileSize": 99116576416},
            library="gguf",
            used_storage=102156972536,
        ))
        self.assertEqual(vq.format, "lecore-vq10sh12")
        self.assertEqual(vq.family, "deepseek-v4.1")
        self.assertEqual(vq.engine, "deepseek_v41")
        ink = classify(_src(
            repo="staccs/Inkling-2-Mini-QWork-IQ4",
            gguf={"architecture": "inkling2_loop", "totalFileSize": 17 * GIB, "total": 26_000_000_000},
            library="gguf",
            card_text="Local edge build for Win WebGPU/ROCm and Apple MLX.",
        ))
        self.assertEqual(ink.format, "gguf-iq4_nl")
        self.assertEqual(ink.family, "inkling")
        self.assertEqual(ink.engine, "inkling2_loop")
        self.assertIn("ROCm", ink.card_note)

    def test_mlx_bits_and_mxfp4(self):
        mlx = classify(_src(
            repo="staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin",
            config={"model_type": "qwen4_moe", "quantization_config": {"bits": 3}},
            library="mlx",
            used_storage=40 * GIB,
            safetensors={"parameters": {"U32": 1, "BF16": 1}, "total": 35_000_000_000},
        ))
        self.assertEqual(mlx.format, "mlx-q3")
        self.assertEqual(mlx.family, "qwen4-moe")
        ergo = classify(_src(
            repo="staccs/Ergo-Qwencoin",
            config={"model_type": "ergo", "quantization_config": {"quant_method": "mxfp4"}, "num_experts": 256},
            used_storage=600 * GIB,
        ))
        self.assertEqual(ergo.format, "mxfp4")
        self.assertEqual(ergo.family, "ergo")
        self.assertIsNone(ergo.engine)

    def test_abliterated_bases_group(self):
        plain = classify(_src(repo="staccs/Qwen4-35B-A3B-Qwencoin", config={"model_type": "qwen4_moe"}))
        ablit = classify(_src(
            repo="staccs/Qwen4-35B-A3B-abliterated-UD-Q4_K_XL-GGUF-Qwencoin",
            config={"model_type": "qwen4_moe"},
            siblings=["model-UD-Q4_K_XL.gguf"],
            gguf={"totalFileSize": 20 * GIB},
        ))
        named = classify(_src(
            repo="staccs/Qwen4-35B-A3B-abliterated-mrfakename-GGUF-Qwencoin",
            config={"model_type": "qwen4_moe"},
            siblings=["weights-Q4_K_M.gguf"],
        ))
        self.assertTrue(ablit.abliterated)
        self.assertFalse(plain.abliterated)
        self.assertEqual(plain.base, ablit.base)
        self.assertEqual(plain.base, named.base)
        self.assertEqual(ablit.format, "gguf-ud-q4_k_xl")

    def test_local_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "config.json").write_text(json.dumps({
                "model_type": "qwen3_5",
                "quantization_config": {"bits": 4, "group_size": 64},
                "_name_or_path": "staccs/Qwen3.5-2B-qwencoin",
            }), encoding="utf-8")
            (root / "model.safetensors").write_bytes(b"x" * 32)
            (root / "README.md").write_text("Runs on MLX.\n", encoding="utf-8")
            profile = classify_mod.classify(__import__("local").read_local(root))
        self.assertEqual(profile.format, "mlx-q4g64")
        self.assertEqual(profile.family, "qwen3.5-dense")
        self.assertEqual(profile.repo, "staccs/Qwen3.5-2B-qwencoin")
        self.assertIn("MLX", profile.card_note)

    def test_specific_gguf_beats_a_generic_name_and_qwen4exp_is_moe(self):
        profile = classify(_src(
            repo="staccs/Qwen3-32B-lecore-GGUF",
            config=None,
            gguf={"architecture": "qwen3", "totalFileSize": 13 * GIB, "total": 32_000_000_000},
            siblings=["Qwen3-32B-Q4_K_M.gguf", "Qwen3-32B-lecore-mix.gguf"],
            library="gguf",
            used_storage=30 * GIB,
        ))
        self.assertEqual(profile.format, "gguf-q4_k_m")
        self.assertEqual(profile.engine, "qwen3")
        qwen4 = classify(_src(
            repo="staccs/Qwen4-35B-A3B-UD-Q4_K_XL-abliterated-GGUF-Qwencoin",
            gguf={"architecture": "qwen4exp", "totalFileSize": 36 * GIB},
            siblings=["Qwen4-35B-A3B-UD-Q4_K_XL-ablit.gguf"],
            library="gguf",
            tags=["rocm", "gguf"],
            card_text="---\ntags:\n  - rocm\n---\n\n# title\n\nA GGUF pack.\n",
        ))
        self.assertEqual(qwen4.engine, "qwen4_moe")
        self.assertEqual(qwen4.family, "qwen4-moe")
        self.assertIn("rocm", qwen4.card_note)

    def test_loyal_6gb_keeps_its_qwen3_8_base_family_and_tq1_0_format(self):
        profile = classify(_src(
            repo="staccs/Loyal-6GB-Qwencoin-GGUF",
            gguf={"architecture": "qwen35", "totalFileSize": 6 * GIB},
            library="gguf",
            tags=["gguf", "ternary", "qwen3.8", "loyal"],
            card_text="loyal-6gb.gguf ternary decoder (TQ1_0) + Q3_K head",
        ))
        self.assertEqual(profile.family, "qwen3.8-dense")
        self.assertEqual(profile.engine, "qwen3_5")
        self.assertEqual(profile.format, "gguf-tq1_0")

    def test_catalog_roundtrip(self):
        path = ROOT / "docs" / "fleet" / "qwencoin-catalog.json"
        if not path.is_file():
            self.skipTest("catalog is written by pull.py")
        payload = json.loads(path.read_text(encoding="utf-8"))
        for row in payload["models"]:
            if row.get("fetch_error"):
                continue
            again = classify(row["evidence"])
            self.assertEqual(again.family, row["family"], row["repo"])
            self.assertEqual(again.format, row["format"], row["repo"])
            self.assertEqual(again.full_precision, row["full_precision"], row["repo"])
            self.assertEqual(again.quantized, row["quantized"], row["repo"])
            self.assertEqual(again.abliterated, row["abliterated"], row["repo"])


if __name__ == "__main__":
    unittest.main()
