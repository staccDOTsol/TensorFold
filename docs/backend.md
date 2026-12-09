# Backend interface

`tools/backend/registry.py` is the plug-in point for a process that has to choose a backend.

Register a backend under one of `rocm`, `mlx`, `mps`, `cpu`. `default_registry()` registers `rocm` and a
quantized CPU fallback. `tensorfold_backends.registry.build_registry()` adds MLX, MPS, and the GGUF CPU
decoder on that same object. There is not a second registry.

`resolve()` with no argument returns the first available backend in that order.
`resolve(name)` returns that backend or refuses it. A registered backend whose runtime is missing is refused, not silently replaced.

The formats those backends accept are quantized: FP8 E4M3, MXFP4, GGUF Q4_K / Q8_0 / IQ4_NL, lecore VQ, and MLX affine.
BF16 is not a format here. gfx1151 has no FP8 or MXFP4 tensor cores, so those values are decoded on the fly
(`tools/backend/dequant.py`, the same vectors as `zig/src/server/device/dequant.zig`) and then multiplied as ordinary floats.
Lecore VQ is an index into the checkpoint's own codebook. A missing codebook is an error.

The CPU entry is the fallback when ROCm is not installed. `zig build native-cpu` is the quantized native CPU server
(MLX 4-bit group 64). It is not a full-precision path.
