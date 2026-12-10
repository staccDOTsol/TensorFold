# Apple Silicon MLX and MPS backends

This page is the quantized path for a 36 GB M3 Pro. It does not change the Zig server or the Metal kernels.
The package is `python/tensorfold_backends`. Its registry is local to this package. When the core device-abstraction
pull request lands, point `tensorfold_backends.registry` at that interface instead of the two classes registered here.

Quantized weights only. The loaders refuse a checkpoint with no MLX quantization block, refuse 16-bit storage, and
refuse BF16 compute. FP8, MXFP, and NVFP names raise `UnsupportedDtype` and the message says they are not supported
on MPS. There is no BF16 fast path.

Abliterated, obliterated, and heretic repo names rank ahead of other repos that fit the same budget. The DeepSeek-V4.1
abliterated VQ11 GGUFs are about 96 GiB and use a codebook this dequantizer does not read, so on a 36 GB Mac the
ranker keeps the fitting lecore MLX repos and refuses those GGUFs.

## What the two backends load

| Repo | Backend | Format |
| --- | --- | --- |
| `staccs/Qwen3-32B-lecore-mlx` | MLX | Per-module affine, group 64. Default 3-bit, embeddings 4-bit, `lm_head` 6-bit, other linears 2/3/4-bit. |
| `staccs/Qwen3-32B-lecore-19g-mlx` | MLX | Same map shape; the published export stayed at 4-bit linears. |
| `staccs/gemma-3-27b-it-lecore-mlx` | MLX | Per-module affine, group 64, 4-bit embeddings. Gemma text is not decoded on MPS. |
| `staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin` | MLX | 3-bit affine core plus per-module overrides. The n-gram PLE table stays on SSD. |
| `staccs/Qwen3-32B-lecore-GGUF` | MPS or CPU | K-quant companion. Packed weights stay resident; one matmul is expanded at a time. |

lecore in these repos is not a separate tensor type. It is MLX affine quantization with a per-module `bits` and
`group_size` under `quantization` in `config.json`. `mlx_lm.load` is the loader for every repo except the Qwen4
SSD-PLE one. That repo's own `ssd_ple.py` is executed only when you pass `--trust-repo-code`. It imports
`mlx_lm.models.qwen4_exp`, so the installed mlx-lm has to be new enough to ship that package.
Generation uses `mlx_lm.sample_utils.make_sampler(temp=0.0)` and passes that object as `sampler`.
mlx-lm 0.32 does not accept `temp` on `generate_step`.

Catalog weight figures are the sizes those model cards and the Qwen4 loader text publish (13.00 GB, 18.62 GB,
17.39 GiB resident, 19.37 GiB of PLE on SSD). This checkout did not weigh the files.

MPS and CPU keep the GGUF payloads packed. Each matmul dequantizes that one tensor and drops it, so the
resident set stays near the file size plus KV, not the float16 expansion (about 8 GB for a 4B, which measured
18.4 GB of footprint). Decode keeps a KV cache. `generate` reads installed RAM with `sysctl -n hw.memsize`
on macOS and `/proc/meminfo` on Linux; `--budget-gib` overrides it. Omit `--backend` and the order is rocm,
mlx, MPS, CPU. A prompt is wrapped with the GGUF `tokenizer.chat_template` or the HF tokenizer template
unless you pass `--raw`. `--backend cpu` is its own registry entry.

## Install on the Mac

From a checkout of this branch, with Python 3.10 or newer:

```sh
python3 -m pip install -e 'python/tensorfold_backends[cpu]'
python3 -m pip install -U mlx mlx-lm huggingface_hub
python3 -m pip install torch
```

`mlx` and `mlx-lm` install on Apple Silicon. The torch wheel has to be the macOS build with MPS, not a CPU-only index.
Check the devices before loading a checkpoint:

```sh
python3 -c 'import mlx.core as mx; print(mx.default_device())'
python3 -c 'import torch; print(torch.backends.mps.is_available())'
```

## Commands to try

```sh
python3 -m tensorfold_backends list

python3 -m tensorfold_backends inspect staccs/Qwen3-32B-lecore-mlx
python3 -m tensorfold_backends inspect staccs/gemma-3-27b-it-lecore-mlx
python3 -m tensorfold_backends inspect staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin

python3 -m tensorfold_backends generate \
  --model staccs/Qwen3-32B-lecore-mlx \
  --prompt "Hello" \
  --max-tokens 64

python3 -m tensorfold_backends generate \
  --backend mlx \
  --model staccs/Qwen4-35B-A3B-MLX-3bit-SSD-PLE-Qwencoin \
  --prompt "Hello" \
  --max-tokens 32 \
  --trust-repo-code
```

The Qwen3 and Qwen4 cards say a 36 GB Mac may need a higher Metal wired limit if the process is killed:

```sh
sudo sysctl iogpu.wired_limit_mb=30000
```

`list` and `inspect` print that command when the resident set is large. PLE bytes are not part of the resident set.

Omit `--backend` and the order is rocm, then mlx, then MPS, then CPU. A `.gguf` path skips mlx.
A prompt is wrapped with the checkpoint's chat template unless you pass `--raw`.

```sh
python3 -m tensorfold_backends inspect /path/to/model-q4_k_m.gguf
python3 -m tensorfold_backends generate \
  --model /path/to/model-q4_k_m.gguf \
  --prompt "Hello" \
  --max-tokens 16
python3 -m tensorfold_backends generate \
  --backend cpu \
  --model /path/to/model-q4_k_m.gguf \
  --prompt "Hello" \
  --max-tokens 16
```

`--backend cpu` is the NumPy path. It uses the same KV cache and the same packed weights.

## Tests

```sh
python3 -m unittest discover -s python/tensorfold_backends/tests -v
```

The quant, fit, ranking, and refusal tests need only the standard library. GGUF and fallback tests skip when numpy
is missing. Tests that would talk to MLX or MPS skip, or assert `BackendUnavailable`, when those runtimes are absent.
Root `pytest` collects the same files; without numpy the GGUF tests skip rather than error at import.

## What was not run

The sampler call, the resident-weight fit, and the KV cache were checked on Linux with CPython 3.12 and numpy.
This host still cannot import `mlx` or allocate an MPS tensor, so the M3 Pro numbers (mlx 0.32.5, mlx-lm 0.32.2,
torch 2.15.0) are from the run that found the bugs, not a re-run of this revision.

## Quantized GGUF on MLX and MPS, checked against llama.cpp

`MlxBackend` now reads a quantized GGUF itself (`tensorfold_backends/mlx_gguf.py`); no conversion step and no mlx-lm.
Q8_0, Q4_0, Q4_1, Q4_K and Q5_K blocks repack bit-exactly into MLX affine groups of 32 (same integers, scale `d*sc`,
bias `-dmin*m`) and run through `mx.quantized_matmul`. Q6_K has 16-wide sub-blocks that MLX groups cannot express,
so its GGUF bytes stay on the GPU: decode reads them through a Metal matvec (`_Q6K_MATVEC`), prefill expands one matrix
per matmul in a compiled graph. Other quant types are expanded once at load and listed in `MlxGGUF.expanded`.
Architectures are the dense, bias-free qwen3/llama GGUFs the MPS path already decodes; Qwen3.5 DeltaNet, Qwen4 MoE
and gemma GGUFs are refused, not approximated.

The MPS backend keeps GGUF blocks packed on the GPU (`torch_dequant.py`) and expands them per matmul, or once to
float16 when that copy fits beside the KV cache (`resident="auto"`, the default; `packed` and `fp16` force either).

`scripts/apple/compare_llama.py` checks both backends against llama.cpp through `scripts/apple/llama_ref.c`
(build: `clang -O2 -Wno-deprecated-declarations -I/opt/homebrew/include scripts/apple/llama_ref.c -L/opt/homebrew/lib -lllama -lggml -lggml-base -Wl,-rpath,/opt/homebrew/lib -o llama_ref`).
Both sides see llama.cpp's token ids for `scripts/apple/ref_prompt.txt` (244 tokens). Measured on an M5 Pro (24 GB),
llama.cpp build 12977 on Metal, float16 activations:

| Model | Backend | top-1 agree | KL mean (ref ‖ ours) | KL max | greedy vs llama.cpp | decode tok/s (llama.cpp) |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen/Qwen3-0.6B Q8_0 | MLX | 99.6% | 1.7e-5 | 6.8e-5 | 64/64 equal | 232 (205-232) |
| Qwen/Qwen3-0.6B Q8_0 | MPS fp16-resident | 99.6% | 1.6e-5 | 1.9e-4 | 64/64 equal | 55.6 |
| Qwen/Qwen3-0.6B Q8_0 | MPS packed | 99.6% | 1.6e-5 | 1.9e-4 | 64/64 equal | 11.0 |
| staccs/Qwen3-4B-Instruct-2507-Qwencoin Q4_K_M | MLX | 98.8% | 1.1e-4 | 1.4e-3 | first 52 of 64 equal | 65.6 (83.2) |
| staccs/Qwen3-4B-Instruct-2507-Qwencoin Q4_K_M | MPS fp16-resident | 98.8% | 9.8e-5 | 1.3e-3 | 32/32 equal | 19.5 |
| staccs/Qwen3-4B-Instruct-2507-Qwencoin Q4_K_M | MPS packed | 98.8% | 9.8e-5 | 1.3e-3 | 32/32 equal | 0.7 |

MLX prefill ran at 1946 tok/s on the 4B (llama.cpp 771-1780) and 12.8k tok/s on the 0.6B. The 4B greedy stream leaves
llama.cpp at token 52 because the Q6_K matvec sums in a different order than llama.cpp's kernel; teacher-forced KL is
unchanged. Packed MPS is a fit-anything path: it re-expands every matrix on every token.
