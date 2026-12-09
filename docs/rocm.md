# TensorFold on ROCm

HIP is how TensorFold runs on AMD GPUs. The server is the same Zig binary as CUDA and Metal, built with `-Dhip=true`.
There is no ROCm release archive. Linux is the primary path. Windows HIP SDK 7.2 is best-effort.

Quantized checkpoints only. FP8 and MXFP4 are decoded to floats on the way in: RDNA 3.5 (gfx1151) has no tensor cores
for those formats. GGUF Q4_K, Q8_0 and IQ4_NL, and lecore VQ given its codebook, use the same on-the-fly decode.
The vectors live in `zig/src/server/device/dequant.zig`. A full-precision checkpoint is not a target.

## The measured 8060S

Windows 11 Pro, Radeon 8060S, gfx1151, 20 CUs, HIP SDK 7.2 at `C:\Program Files\AMD\ROCm\7.2`.
`hipInfo` reports `totalGlobalMem` 78.19 GB. The machine has 128 GB installed and a 4 GB BIOS carve-out.
The weight budget is 78.19 GB. It is not 128 GB, and it is not the 4 GB carve-out.

`tensorfold device` treats a gfx115x dedicated figure of 8 GiB or less as that carve-out and does not turn it into a
budget. A larger reported window is the budget, still not installed RAM. When the HIP runtime is open, admission
caps an integrated GPU at the driver's total when that total is below installed RAM.

## Linux

ROCm that can compile gfx1151 (6.4 or newer, or 7.x). Zig 0.17.0, the version in `.zig-version`.

```sh
zig build native-hip -Dhip=true -Dhip-arch=gfx1151 -Dhipcc=/opt/rocm/bin/hipcc -Doptimize=ReleaseFast
./zig-out/native-hip/bin/tensorfold-native device
./zig-out/native-hip/bin/tensorfold-native capabilities --json
```

`hipInfo` should name gfx1151. If it does not, `HSA_OVERRIDE_GFX_VERSION=11.5.1` selects that code object.
Do not set it to `11.0.0`: that hides gfx1151 and the server refuses a GPU its kernels were not built for.

Without a GPU, the host checks are:

```sh
zig build test-device
python3 -m unittest tools.backend.test_registry
```

`test-device` includes the carve-out budget and the quantized decoders. The Python test is the registry and the same vectors.

A container recipe is `Dockerfile.rocm`. It is a source build, not a published image, and it was not run in CI.

## Windows

From a prompt that has `cl.exe` on `PATH`:

```bat
zig build native-hip -Dhip=true -Dhip-arch=gfx1151 ^
  -Dhipcc="C:\Program Files\AMD\ROCm\7.2\bin\hipcc.exe"
hipInfo
```

The Windows HIP SDK does not implement cooperative launches, so a grid that asks for one runs plain. The engine's own
launches do not use them. More of the Windows build is in [WINDOWS.md](WINDOWS.md).

## CPU fallback

When no HIP runtime is present, `tools/backend/registry.py` resolves to `cpu`. That path decodes the same quantized
formats on the host. The native quantized CPU server, for an MLX 4-bit group-64 Qwen3.5 checkpoint, is:

```sh
zig build native-cpu
./zig-out/native-cpu/bin/tensorfold-native --help
```

## What was run here

The host checks above were run on a Linux VM with no AMD GPU and no Apple GPU. hipInfo, a gfx1151 kernel launch, and
a served quantized checkpoint were not run. Those need the 8060S or another gfx1151 machine.
