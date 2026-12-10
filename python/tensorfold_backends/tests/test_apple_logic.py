"""CPU tests for quant maps, the 36 GB fit, ranking, and refusals. No mlx and no GPU."""

import io
import json
import subprocess
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from tensorfold_backends.catalog import KnownModel, is_uncensored, owner_models, select_model
from tensorfold_backends.cli import main
from tensorfold_backends.errors import BackendUnavailable, FullPrecisionRefused, UnsupportedDtype
from tensorfold_backends.kernels import dispatch, mps_available, refuse_dtype
from tensorfold_backends.chat_template import render_chat
from tensorfold_backends.memory import M3_PRO_BYTES, kv_bytes, parse_meminfo, parse_sysctl_memsize, qwen3_resident
from tensorfold_backends.quant_map import choose_loader, parse_quantization
from tensorfold_backends.registry import get, names, prefer_backend


FIXTURES = Path(__file__).resolve().parent / "fixtures"


class QuantMapTests(unittest.TestCase):
    def test_lecore_histogram_and_loader(self):
        config = json.loads((FIXTURES / "qwen3_lecore.json").read_text(encoding="utf-8"))
        quant = parse_quantization(config)
        self.assertTrue(quant.lecore)
        self.assertEqual(quant.bits, 3)
        self.assertEqual(quant.group_size, 64)
        self.assertEqual(quant.mode, "affine")
        self.assertEqual(quant.histogram, {2: 1, 4: 1, 6: 1})
        self.assertEqual(quant.embed_bits(), 4)
        self.assertEqual(quant.lm_head_bits(), 6)
        self.assertEqual(choose_loader(config), "mlx_lm")

    def test_qwen4_uses_the_ssd_loader(self):
        config = json.loads((FIXTURES / "qwen4_ssd.json").read_text(encoding="utf-8"))
        self.assertEqual(choose_loader(config), "ssd_ple")
        quant = parse_quantization(config)
        self.assertEqual(quant.embed_bits(), 8)
        self.assertEqual(quant.lm_head_bits(), 8)

    def test_full_precision_and_fp8_are_refused(self):
        plain = json.loads((FIXTURES / "full_precision.json").read_text(encoding="utf-8"))
        with self.assertRaises(FullPrecisionRefused) as full:
            parse_quantization(plain)
        self.assertIn("full-precision", str(full.exception))
        mxfp = json.loads((FIXTURES / "mxfp8.json").read_text(encoding="utf-8"))
        with self.assertRaises(UnsupportedDtype) as fp8:
            parse_quantization(mxfp)
        self.assertIn("mxfp8", str(fp8.exception))
        self.assertIn("MPS", str(fp8.exception))

    def test_sixteen_bit_block_is_full_precision(self):
        config = {"quantization": {"bits": 16, "group_size": 64, "mode": "affine"}}
        with self.assertRaises(FullPrecisionRefused):
            parse_quantization(config)

    def test_uniform_four_bit_is_not_called_lecore(self):
        quant = parse_quantization({"quantization": {"bits": 4, "group_size": 64, "mode": "affine"}})
        self.assertFalse(quant.lecore)
        self.assertEqual(quant.bits, 4)


class MemoryTests(unittest.TestCase):
    def test_qwen3_kv_is_two_gib_at_8k(self):
        self.assertEqual(kv_bytes(64, 8, 128, 8192), 2 * 1024 ** 3)

    def test_layerwise_resident_matches_the_hand_count(self):
        resident, kv = qwen3_resident(32, 1, 64, 8, 4, 2, 8, False, 1)
        self.assertEqual(kv, 64)
        self.assertEqual(resident, 19520)

    def test_owner_selection_prefers_a_fitting_abliteration(self):
        self.assertTrue(is_uncensored("org/Model-abliterated-lecore"))
        self.assertTrue(is_uncensored("org/Model-obliterated"))
        self.assertFalse(is_uncensored("staccs/Qwen3-32B-lecore-mlx"))
        chosen, fit = select_model(owner_models())
        self.assertEqual(chosen.repo, "staccs/Qwen3-32B-lecore-mlx")
        self.assertNotEqual(fit.level, "refuse")
        self.assertLess(fit.resident, M3_PRO_BYTES)
        deep = [row for row in owner_models() if "abliterated" in row.repo][0]
        deep_fit = select_model([deep])[1]
        self.assertEqual(deep_fit.level, "refuse")
        small = KnownModel(
            "org/tiny-abliterated-mlx", "qwen3", "mlx", "lecore-mlx", 1_000_000_000,
            {"hidden": 32, "layers": 1, "intermediate": 64, "vocab": 8, "heads": 4,
             "kv_heads": 2, "head_dim": 8, "tied": False, "full_layers": 1},
            True, "synthetic",
        )
        winner, _fit = select_model([chosen, small])
        self.assertEqual(winner.repo, small.repo)

    def test_wired_limit_is_named_for_the_13gb_export(self):
        _model, fit = select_model(owner_models())
        text = " ".join(fit.messages)
        self.assertIn("iogpu.wired_limit_mb=30000", text)


class RegistryTests(unittest.TestCase):
    def test_import_does_not_pull_mlx_or_torch(self):
        root = str(Path(__file__).resolve().parents[1])
        script = (
            "import sys\n"
            f"sys.path.insert(0, {root!r})\n"
            "import tensorfold_backends\n"
            "assert 'mlx' not in sys.modules, sorted(sys.modules)\n"
            "assert 'torch' not in sys.modules, sorted(sys.modules)\n"
            "assert tensorfold_backends.names() == ('rocm', 'mlx', 'mps', 'cpu')\n"
        )
        ran = subprocess.run([sys.executable, "-c", script], capture_output=True, text=True, check=False)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        self.assertEqual(names(), ("rocm", "mlx", "mps", "cpu"))

    def test_auto_backend_is_mlx_then_mps_then_cpu(self):
        self.assertEqual(prefer_backend("model.gguf", rocm=True, mlx=True, mps=True), "rocm")
        self.assertEqual(prefer_backend("staccs/Qwen3-32B-lecore-mlx", mlx=True, mps=True), "mlx")
        self.assertIsNone(prefer_backend("staccs/Qwen3-32B-lecore-mlx", mlx=False, mps=True))
        self.assertEqual(prefer_backend("model.gguf", mlx=True, mps=True), "mps")
        self.assertEqual(prefer_backend("model.gguf", mlx=True, mps=False), "cpu")

    def test_generate_passes_sampler_not_temp(self):
        import types
        recorded = {}

        def generate(model, tokenizer, prompt, **kwargs):
            recorded.update(kwargs)
            return "ok"

        fake = types.ModuleType("mlx_lm")
        fake.generate = generate
        sample = types.ModuleType("mlx_lm.sample_utils")

        def make_sampler(temp=0.0):
            return ("sampler", temp)

        sample.make_sampler = make_sampler
        saved = {name: sys.modules.get(name) for name in ("mlx_lm", "mlx_lm.sample_utils")}
        sys.modules["mlx_lm"] = fake
        sys.modules["mlx_lm.sample_utils"] = sample
        try:
            result = get("mlx").generate(
                {"model": object(), "tokenizer": object()}, "Hi", max_tokens=4, context=8,
            )
        finally:
            for name, module in saved.items():
                if module is None:
                    sys.modules.pop(name, None)
                else:
                    sys.modules[name] = module
        self.assertEqual(result["text"], "ok")
        self.assertNotIn("temp", recorded)
        self.assertEqual(recorded["sampler"], ("sampler", 0.0))
        self.assertEqual(recorded["max_kv_size"], 8)
        self.assertFalse(recorded["verbose"])

    def test_mlx_load_is_unavailable_without_the_wheel(self):
        backend = get("mlx")
        if backend.available():
            self.skipTest("mlx is installed; this host suite does not download weights")
        with self.assertRaises(BackendUnavailable) as missing:
            backend.load(str(FIXTURES / "qwen3_lecore.json"))
        self.assertIn("mlx", str(missing.exception))

    def test_ssd_ple_requires_trust_before_it_asks_for_mlx(self):
        backend = get("mlx")
        with self.assertRaises(Exception) as caught:
            backend.load(str(FIXTURES / "qwen4_ssd.json"), trust_repo_code=False)
        self.assertIn("trust_repo_code", str(caught.exception))
        self.assertNotIsInstance(caught.exception, BackendUnavailable)

    def test_mps_device_skips_when_absent(self):
        if mps_available():
            self.skipTest("MPS is available; this host suite does not claim a device result")
        self.assertFalse(mps_available())

    def test_fp8_and_bf16_kernel_names_are_refused(self):
        with self.assertRaises(UnsupportedDtype) as fp8:
            dispatch("fp8_gemm")
        self.assertIn("FP8", str(fp8.exception))
        self.assertIn("MPS", str(fp8.exception))
        with self.assertRaises(UnsupportedDtype):
            refuse_dtype("torch.float8_e4m3fn")
        with self.assertRaises(FullPrecisionRefused) as bf16:
            refuse_dtype("bfloat16")
        self.assertIn("BF16", str(bf16.exception))

    def test_cli_list_and_refuses_full_precision(self):
        stdout = io.StringIO()
        with redirect_stdout(stdout):
            self.assertEqual(main(["list"]), 0)
        self.assertIn("staccs/Qwen3-32B-lecore-mlx", stdout.getvalue())
        self.assertIn("abliterated", stdout.getvalue())
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            status = main(["inspect", str(FIXTURES / "full_precision.json")])
        self.assertEqual(status, 1)
        self.assertIn("full-precision", stderr.getvalue())
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            status = main(["generate", "--backend", "cpu", "--model", "unused.gguf", "--prompt", "Hi"])
        self.assertEqual(status, 1)
        self.assertIn("backend cpu", stderr.getvalue())
        self.assertNotIn("unknown backend", stderr.getvalue())
        stderr = io.StringIO()
        with redirect_stderr(stderr):
            status = main(["generate", "--model", "unused.gguf", "--prompt", "Hi"])
        self.assertEqual(status, 1)
        self.assertRegex(stderr.getvalue(), r"backend (mps|cpu)")
        self.assertNotIn("unknown backend", stderr.getvalue())

    def test_memory_parsers_and_chat_markers(self):
        self.assertEqual(parse_sysctl_memsize("25769803776\n"), 24 * 1024 ** 3)
        self.assertEqual(parse_meminfo("MemTotal: 1024 kB\n"), 1024 * 1024)
        rendered = render_chat("<|im_start|>{%", "Hello")
        self.assertIn("<|im_start|>user\nHello<|im_end|>", rendered)
        self.assertTrue(rendered.endswith("<|im_start|>assistant\n"))


if __name__ == "__main__":
    unittest.main()
