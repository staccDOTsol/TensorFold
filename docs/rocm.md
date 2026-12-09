# TensorFold on ROCm

HIP is how TensorFold runs on AMD GPUs. The server is the same Zig binary as CUDA and Metal, built with `-Dhip=true`.
There is no ROCm release archive. Linux is the primary path. Windows HIP SDK 7.2 is best-effort.

Quantized checkpoints only. FP8 and MXFP4 are decoded to floats on the way in: RDNA 3.5 (gfx1151) has no tensor cores
for those formats. GGUF Q4_K, Q8_0 and IQ4_NL, and lecore VQ given its codebook, use the same on-the-fly decode.
The vectors live in `zig/src/server/device/dequant.zig`. A full-precision checkpoint is not a target.

## The measured 8060S

Windows 11 Pro, DESKTOP-F7JEG1T, Radeon 8060S, gfx1151, 20 CUs, HIP SDK 7.2 at `C:\Program Files\AMD\ROCm\7.2`.
With BIOS VGM set to 96 GB, `hipInfo` reports `totalGlobalMem` 107.87 GB and `hipMemGetInfo` free 107.72 GB.
Windows then sees 31.6 GB of system RAM. That 31.6 GB is the leftover after the carve-out. It is not a cap.
The weight budget is 107.87 GB. A dedicated figure of 8 GiB or less is still only a small BIOS carve-out, and
`tensorfold device` does not turn that into a budget. Other VGM sizes need a fresh `hipInfo` reading. This 96 GB
mapping is the one measurement.

### DeepSeek-V4.1-Flash-1017, abliterated lecore VQ

The quantized pack is about 99–107 GB, against 107.72 GB free.

- At 99 GB of weights, headroom after a 512 MiB scratch reserve is about 8.2 GB.
- At 107 GB, headroom is about 0.7 GB.
- Planning KV is FP8 compressed, 61 layers times 576 bytes (512 kv-lora + 64 rope), 35136 bytes per token.
  That is on the order of 2e5 tokens at 99 GB and a few thousand tokens at 107 GB.
- The 107 GB end is at the edge: the weights fit in 107.87 GB, and the KV does not have room to grow.

No BF16 or FP16 weight path. The pack stays lecore VQ.

## llama.cpp with ggml-hip (GGUF companion)

The GGUF members of the fleet (Q4_K_M, IQ4_NL, Q8_0, and the abliterated quants) can run beside TensorFold
through llama.cpp's HIP backend. Quantized GGUF only. Do not point it at a BF16 or FP16 weight file.

`scripts/windows/build-llama-cpp-hip.bat` configures `GGML_HIP=ON` and `GPU_TARGETS=gfx1151` against
HIP SDK 7.2. Current llama.cpp ignores `AMDGPU_TARGETS`. The script uses Ninja and ROCm `clang` / `clang++`:
the Visual Studio generator's `cl.exe` ignores `--offload-arch`, and then `ggml-hip.dll` is never produced.
A space in `C:\Program Files\AMD\ROCm\7.2` is split by clang, so the script uses that directory's 8.3 name,
or a `C:\rocm72` junction when short names are disabled. The build fails if `ggml-hip.dll` is missing.
`ninja.exe` must be on `PATH`. From a prompt that can create a junction:

```bat
git clone --depth 1 https://github.com/ggml-org/llama.cpp
cd llama.cpp
..\TensorFold\scripts\windows\build-llama-cpp-hip.bat
build-hip\bin\llama-cli.exe -m model-Q4_K_M.gguf -n 32
```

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
