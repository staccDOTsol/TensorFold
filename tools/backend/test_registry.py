"""CPU checks for the backend registry and the quantized decoders. No GPU and no full-precision weights."""

import math
import struct
import unittest

from tools.backend.dequant import e2m1, e4m3, iq4_nl, lecore_vq, mxfp4, q4k, q8_0, ue8m0
from tools.backend.registry import ORDER, QUANTIZED_FORMATS, CpuBackend, Registry, RocmBackend, default_registry


class RegistryTest(unittest.TestCase):
    def test_preference_and_reserved_names(self):
        self.assertEqual(ORDER, ("rocm", "mlx", "mps", "cpu"))
        self.assertNotIn("bf16", QUANTIZED_FORMATS)
        registry = Registry()
        with self.assertRaises(ValueError):
            registry.register(type("Odd", (), {"name": "cuda", "available": lambda self: True, "formats": lambda self: ()})())

    def test_cpu_is_the_fallback_when_rocm_is_absent(self):
        registry = default_registry()
        # This VM has no HIP runtime, so the order lands on CPU. A machine with libamdhip64 resolves to rocm.
        if RocmBackend().available():
            self.assertEqual(registry.resolve().name, "rocm")
        else:
            self.assertEqual(registry.resolve().name, "cpu")
        self.assertEqual(registry.resolve("cpu").name, "cpu")
        with self.assertRaises(KeyError):
            registry.resolve("mlx")  # the Apple backend registers this name itself
        self.assertTrue(CpuBackend().available())
        self.assertNotIn("bf16", CpuBackend().formats())

    def test_override_refuses_a_registered_backend_that_is_down(self):
        registry = Registry()
        registry.register(type("Down", (), {"name": "rocm", "available": lambda self: False, "formats": lambda self: ()})())
        registry.register(CpuBackend())
        with self.assertRaises(RuntimeError):
            registry.resolve("rocm")
        self.assertEqual(registry.resolve().name, "cpu")


class DequantTest(unittest.TestCase):
    def test_same_vectors_as_the_zig_decoder(self):
        self.assertEqual(e4m3(0x38), 1.0)
        self.assertEqual(e4m3(0xB8), -1.0)
        self.assertTrue(math.isnan(e4m3(0x7F)))
        self.assertEqual(e2m1(1), 0.5)
        self.assertEqual(e2m1(8 | 7), -6.0)
        self.assertEqual(ue8m0(127), 1.0)
        block = bytes([127, 6]) + bytes(15)
        self.assertEqual(mxfp4(block)[0], 4.0)
        self.assertEqual(mxfp4(block)[16], 0.0)
        q8 = struct.pack("<e", 1.0) + struct.pack("<b", 3) + struct.pack("<b", -2) + bytes(30)
        self.assertEqual(q8_0(q8)[:2], [3.0, -2.0])
        q = bytearray(144)
        q[0:2] = struct.pack("<e", 1.0)
        q[2:4] = struct.pack("<e", 1.0)
        q[4] = 1
        q[16] = 0x03
        self.assertEqual(q4k(bytes(q))[0], 3.0)
        self.assertEqual(q4k(bytes(q))[1], 0.0)
        iq = bytearray(struct.pack("<e", 1.0) + bytes(16))
        iq[2] = 0x80
        row = iq4_nl(bytes(iq))
        self.assertEqual(row[0], -127.0)
        self.assertEqual(row[16], 1.0)
        with self.assertRaises(ValueError):
            lecore_vq(0, 10, [])
        with self.assertRaises(ValueError):
            lecore_vq(0, 8, [1.0, 2.0])
        book = [0.0] * 1024
        book[7] = 1.5
        self.assertEqual(lecore_vq(7, 10, book), 1.5)


if __name__ == "__main__":
    unittest.main()
