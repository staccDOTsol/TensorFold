"""Fleet-index layers, strict gaps, and the baseline's new-gap rule. No network."""
import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from backend.registry import QUANTIZED_FORMATS
from fleet_index_layers import (
    CORE_LAYERS,
    REPORT_ORDER,
    TENSORFOLD_FORMATS,
    evaluate,
    new_gaps,
    render_markdown,
)


def _model(**kwargs):
    base = {"repo": "staccs/example", "tags": [], "card": "", "files": [], "library": "", "config": {}}
    base.update(kwargs)
    return base


class LayerTests(unittest.TestCase):
    def test_tensorfold_formats_match_the_rocm_registry(self):
        self.assertEqual(tuple(TENSORFOLD_FORMATS), tuple(QUANTIZED_FORMATS))

    def test_gguf_ablit_repo_hits_qwencoin_quant_and_deploy(self):
        result = evaluate(_model(
            repo="staccs/Qwen3.5-9B-Ablit-Qwencoin-GGUF",
            tags=["gguf", "abliterated", "qwencoin", "leanify"],
            card="A quantized QwenCoin card.",
            files=["README.md", "model-IQ4_NL.gguf", "model-Q4_K_M.gguf", "model-Q8_0.gguf", "mmproj-BF16.gguf"],
            library="gguf",
        ))
        self.assertEqual(result["bucket"], "qwencoin")
        self.assertTrue(result["layers"]["qwencoin"])
        self.assertTrue(result["layers"]["leanify"])
        self.assertTrue(result["layers"]["abliterated"])
        self.assertTrue(result["layers"]["quantized"])
        self.assertTrue(result["layers"]["tensorfold"])
        self.assertTrue(result["layers"]["deploy"])
        self.assertEqual(result["missing"], [])
        self.assertIn("gguf-q4_k", result["formats"])
        self.assertIn("gguf-q8_0", result["formats"])
        self.assertIn("gguf-iq4_nl", result["formats"])

    def test_bf16_repo_misses_every_core_layer(self):
        result = evaluate(_model(
            repo="staccs/Ergo-bf16-Qwencoin",
            tags=["qwencoin", "bf16"],
            card="Full precision weights. A separate Q4_K_M GGUF exists in another repo.",
            files=["README.md", "model.safetensors"],
        ))
        self.assertEqual(result["missing"], list(CORE_LAYERS))
        self.assertFalse(result["layers"]["quantized"])
        self.assertFalse(result["layers"]["tensorfold"])
        self.assertFalse(result["layers"]["deploy"])

    def test_qwork_q8_bucket_and_format(self):
        result = evaluate(_model(
            repo="staccs/Inkling-2-Mini-QWork-Q8",
            tags=["qwork", "gguf"],
            card="Q8_0 card.",
            files=["README.md", "model-Q8_0.gguf"],
            library="gguf",
        ))
        self.assertEqual(result["bucket"], "qwork")
        self.assertIn("gguf-q8_0", result["formats"])
        self.assertEqual(result["missing"], [])

    def test_mxfp8_is_quantized_and_not_a_tensorfold_format(self):
        result = evaluate(_model(
            repo="staccs/Ergo-mxfp8-Qwencoin",
            tags=["qwencoin", "mxfp8"],
            card="MXFP8 weights.",
            files=["README.md", "model.safetensors"],
        ))
        self.assertTrue(result["layers"]["quantized"])
        self.assertFalse(result["layers"]["tensorfold"])
        self.assertIn("tensorfold", result["missing"])

    def test_lecore_mlx_is_affine_and_deploys(self):
        result = evaluate(_model(
            repo="staccs/Qwen3-32B-lecore-mlx",
            tags=["mlx"],
            card="MLX affine lecore.",
            files=["README.md", "model.safetensors"],
            library="mlx",
            config={"quantization_config": {"bits": 4, "group_size": 64}},
        ))
        self.assertIn("mlx-affine", result["formats"])
        self.assertTrue(result["layers"]["deploy"])
        self.assertEqual(result["missing"], [])

    def test_lecore_vq_gguf(self):
        result = evaluate(_model(
            repo="staccs/DeepSeek-V4.1-Flash-1017-abliterated-lecore-vq11cal-GGUF",
            card="lecore VQ",
            files=["README.md", "model-vq11cal.gguf"],
        ))
        self.assertIn("lecore-vq", result["formats"])
        self.assertTrue(result["layers"]["abliterated"])
        self.assertEqual(result["missing"], [])

    def test_hrr_is_not_a_tensorfold_format(self):
        result = evaluate(_model(
            repo="staccs/Qwen3-32B-lecore-hrr",
            card="lecore HRR",
            files=["README.md", "model.safetensors"],
        ))
        self.assertTrue(result["layers"]["quantized"])
        self.assertNotIn("lecore-vq", result["formats"])
        self.assertIn("tensorfold", result["missing"])

    def test_fetch_error_fails_every_core_layer(self):
        result = evaluate(_model(fetch_error="HTTPError"))
        self.assertEqual(result["missing"], list(CORE_LAYERS))

    def test_report_order_and_new_gaps(self):
        rows = [
            evaluate(_model(repo="staccs/only-leanify", tags=["leanify"], card="x", files=["README.md", "a-Q4_K_M.gguf"])),
            evaluate(_model(repo="staccs/Ergo-bf16-Qwencoin", tags=["qwencoin"], files=["model.safetensors"])),
        ]
        text = render_markdown(rows, owner="staccs", strict=True)
        positions = [text.index(f"## {name}") for name in REPORT_ORDER]
        self.assertEqual(positions, sorted(positions))
        self.assertIn("Strict: fail", text)
        baseline = {"models": {"staccs/Ergo-bf16-Qwencoin": ["quantized", "tensorfold", "deploy"]}}
        self.assertEqual(new_gaps(rows, baseline), [])
        self.assertEqual(new_gaps(rows, {"models": {}}), [
            ("staccs/Ergo-bf16-Qwencoin", "quantized"),
            ("staccs/Ergo-bf16-Qwencoin", "tensorfold"),
            ("staccs/Ergo-bf16-Qwencoin", "deploy"),
        ])

    def test_checked_in_baseline_is_a_gap_list(self):
        path = Path(__file__).resolve().parents[1] / "docs" / "fleet" / "fleet_baseline.json"
        if not path.is_file():
            self.skipTest("baseline is written by the fleet fetch")
        data = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(data["core_layers"], list(CORE_LAYERS))
        self.assertEqual(data["owner"], "staccs")
        for repo, missing in data["models"].items():
            self.assertTrue(repo.startswith("staccs/"))
            self.assertTrue(set(missing) <= set(CORE_LAYERS))
            self.assertTrue(missing)


if __name__ == "__main__":
    unittest.main()
