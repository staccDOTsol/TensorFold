"""Backend selection, variant rank and gfx1151 memory. No network."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from classify import classify
from compat import assess
from memory import GIB, WINDOWS_HIP_ADDRESSABLE, WINDOWS_HIP_FREE, Probe, rocm_budget, strix_halo_linux, strix_halo_windows
from selection import rank_variants, select, select_base

WINDOWS = strix_halo_windows()
LINUX = strix_halo_linux()


def _src(**kwargs):
    base = {
        "repo": "staccs/example",
        "kind": "model",
        "config": {"model_type": "qwen3_5", "quantization_config": {"bits": 4, "group_size": 64}},
        "siblings": [],
        "safetensors": {"total": 2_000_000_000, "parameters": {"U32": 1}},
        "gguf": None,
        "used_storage": 2 * GIB,
        "library": "mlx",
        "tags": [],
        "card_text": "",
        "pipeline": "text-generation",
        "tier_note": "",
    }
    base.update(kwargs)
    return base


class MemoryTests(unittest.TestCase):
    def test_windows_budget_is_the_hip_pool(self):
        budget = rocm_budget(WINDOWS)
        self.assertEqual(budget.total, WINDOWS_HIP_ADDRESSABLE)
        self.assertEqual(budget.room, WINDOWS_HIP_FREE - (WINDOWS_HIP_ADDRESSABLE // 32))
        self.assertGreater(budget.room, 100 * GIB)
        self.assertLess(budget.room, WINDOWS_HIP_ADDRESSABLE)
        self.assertNotEqual(budget.total, WINDOWS.physical)

    def test_linux_gtt_is_not_the_carveout(self):
        carve = Probe(
            os="linux", gfx="gfx1151", integrated=True,
            hip_total=4 * GIB, hip_free=4 * GIB, dedicated_vram=4 * GIB,
            mem_total=128 * GIB, mem_available=110 * GIB,
        )
        small = rocm_budget(carve)
        self.assertEqual(small.source, "carve_out")
        self.assertLess(small.room, 4 * GIB)
        wide = rocm_budget(LINUX)
        self.assertEqual(wide.source, "host")
        self.assertGreater(wide.room, 90 * GIB)
        self.assertGreater(wide.room, small.room)

    def test_past_the_measured_pool_misses_windows_and_the_receipt_gtt(self):
        profile = classify(_src(repo="staccs/Qwen3.5-9B-Qwencoin", used_storage=110 * GIB))
        windows = assess(profile, "rocm", WINDOWS)
        linux = assess(profile, "rocm", LINUX)
        self.assertEqual(windows.status, "too big")
        self.assertIn("Linux GTT", windows.note)
        self.assertEqual(linux.status, "too big")

    def test_a_windows_miss_names_linux_when_that_gtt_still_fits(self):
        wide = Probe(
            os="linux", gfx="gfx1151", integrated=True,
            hip_total=120 * GIB, hip_free=120 * GIB, dedicated_vram=512 * 1024 * 1024,
            mem_total=160 * GIB, mem_available=150 * GIB,
        )
        profile = classify(_src(repo="staccs/Qwen3.5-9B-Qwencoin", used_storage=110 * GIB))
        windows = assess(profile, "rocm", WINDOWS, linux=wide)
        self.assertEqual(windows.status, "too big")
        self.assertIn("within the Linux GTT", windows.note)


class SelectTests(unittest.TestCase):
    def test_gfx1151_picks_rocm_for_native_mlx(self):
        decision = select("staccs/Qwen3.5-2B-qwencoin", machine=WINDOWS, source=_src(
            repo="staccs/Qwen3.5-2B-qwencoin",
        ))
        self.assertEqual(decision.backend, "rocm")
        self.assertEqual(decision.status, "native")
        self.assertEqual(decision.assessments["cpu"], "native")

    def test_full_precision_is_not_selected(self):
        decision = select("staccs/Ergo-bf16-Qwencoin", machine=WINDOWS, source=_src(
            repo="staccs/Ergo-bf16-Qwencoin",
            config={"model_type": "ergo"},
            library="transformers",
            safetensors={"parameters": {"BF16": 100}, "total": 100},
            used_storage=2 * GIB,
        ))
        self.assertIsNone(decision.backend)
        self.assertEqual(decision.status, "not targeted: full precision")

    def test_qwen3_gguf_dequants_on_rocm(self):
        decision = select("staccs/Qwen3-4B-Instruct-2507-Qwencoin", machine=WINDOWS, source=_src(
            repo="staccs/Qwen3-4B-Instruct-2507-Qwencoin",
            config={"model_type": "qwen3"},
            library="gguf",
            safetensors={"parameters": {"BF16": 4022468096}, "total": 4022468096},
            gguf={"total": 4022468096, "totalFileSize": 2497301792, "architecture": "qwen3"},
            siblings=["Qwen3-4B-Instruct-2507-Qwencoin-Q4_K_M.gguf"],
            used_storage=8 * GIB,
        ))
        self.assertEqual(decision.backend, "rocm")
        self.assertEqual(decision.status, "dequant fallback")

    def test_qwen4_mlx_needs_a_hip_kernel_and_mlx_can_take_q4(self):
        source = _src(
            repo="staccs/Qwen4-35B-A3B-Qwencoin",
            config={"model_type": "qwen4_moe", "quantization_config": {"bits": 4, "group_size": 64}},
            used_storage=20 * GIB,
        )
        on_halo = select(source["repo"], machine=WINDOWS, source=source)
        self.assertIsNone(on_halo.backend)
        self.assertEqual(on_halo.status, "needs new kernel")
        mac = Probe(os="macos", physical=128 * GIB, available_backends=("mlx", "mps", "cpu"))
        on_mac = select(source["repo"], machine=mac, source=source)
        self.assertEqual(on_mac.backend, "mlx")
        self.assertEqual(on_mac.status, "native")
        three = classify(_src(
            repo="staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin",
            config={"model_type": "qwen4_moe", "quantization_config": {"bits": 3}},
            used_storage=40 * GIB,
        ))
        self.assertEqual(assess(three, "mlx", mac).status, "needs new kernel")

    def test_cpu_when_the_hip_pool_cannot_hold_the_file(self):
        source = _src(repo="staccs/Qwen3.5-2B-qwencoin", used_storage=110 * GIB)
        decision = select(source["repo"], machine=WINDOWS, source=source)
        self.assertEqual(decision.backend, "cpu")
        self.assertEqual(decision.status, "native")

    def test_abliterated_quant_ranks_first_and_full_precision_last(self):
        full = classify(_src(
            repo="staccs/Qwen4-35B-A3B-bf16-Qwencoin",
            config={"model_type": "qwen4_moe"},
            library="transformers",
            safetensors={"parameters": {"BF16": 10}, "total": 10},
        ))
        plain = classify(_src(
            repo="staccs/Qwen4-35B-A3B-FP8-Qwencoin",
            config={"model_type": "qwen4_moe", "quantization_config": {"quant_method": "fp8"}},
            library="transformers",
            used_storage=30 * GIB,
        ))
        ablit = classify(_src(
            repo="staccs/Qwen4-35B-A3B-OBLITERATED-MLX-Qwencoin",
            config={"model_type": "qwen4_moe", "quantization_config": {"bits": 4, "group_size": 64}},
            used_storage=20 * GIB,
        ))
        ranked = rank_variants([full, plain, ablit])
        self.assertEqual([item.repo for item in ranked], [ablit.repo, plain.repo, full.repo])
        mac = Probe(os="macos", physical=128 * GIB, available_backends=("mlx", "cpu"))
        picked = select_base([full, plain, ablit], machine=mac)
        self.assertEqual(picked.repo, ablit.repo)
        self.assertEqual(picked.backend, "mlx")

    def test_skips_an_abliterated_repo_that_does_not_fit(self):
        huge = classify(_src(
            repo="staccs/Qwen3.5-9B-Ablit-Qwencoin",
            config={"model_type": "qwen3_5", "quantization_config": {"bits": 4, "group_size": 64}},
            used_storage=200 * GIB,
        ))
        small = classify(_src(
            repo="staccs/Qwen3.5-9B-Qwencoin",
            config={"model_type": "qwen3_5", "quantization_config": {"bits": 4, "group_size": 64}},
            used_storage=8 * GIB,
        ))
        self.assertEqual(rank_variants([small, huge])[0].repo, huge.repo)
        picked = select_base([small, huge], machine=WINDOWS)
        self.assertEqual(picked.repo, small.repo)
        self.assertEqual(picked.backend, "rocm")
        self.assertIn(huge.repo, picked.considered)

    def test_physical_ram_does_not_admit_a_model_the_hip_pool_rejects(self):
        profile = classify(_src(repo="staccs/Qwen3.5-9B-Qwencoin", used_storage=110 * GIB))
        self.assertGreater(WINDOWS.physical, profile.weight_bytes)
        decision = select(profile.repo, machine=WINDOWS, source=_src(
            repo=profile.repo, used_storage=110 * GIB,
        ))
        self.assertNotEqual(decision.backend, "rocm")
        self.assertEqual(decision.assessments["rocm"], "too big")


if __name__ == "__main__":
    unittest.main()
