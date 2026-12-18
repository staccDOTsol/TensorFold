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
| `staccs/Qwen3-32B-lecore-GGUF` | MPS | K-quant companion (Q2_K, Q3_K, Q4_K, Q8_0). Dequantized to float16 one layer at a time. |

lecore in these repos is not a separate tensor type. It is MLX affine quantization with a per-module `bits` and
`group_size` under `quantization` in `config.json`. `mlx_lm.load` is the loader for every repo except the Qwen4
SSD-PLE one. That repo's own `ssd_ple.py` is executed only when you pass `--trust-repo-code`. It imports
`mlx_lm.models.qwen4_exp`, so the installed mlx-lm has to be new enough to ship that package.

Catalog weight figures are the sizes those model cards and the Qwen4 loader text publish (13.00 GB, 18.62 GB,
17.39 GiB resident, 19.37 GiB of PLE on SSD). This checkout did not weigh the files.

A 32B GGUF expanded to a full float16 matrix does not fit in 36 GB. The MPS loader therefore keeps the file on disk
and dequantizes the embedding, the head, and one layer at a time. That decode is a correctness path. It re-reads the
GGUF on every token. Use the MLX backend when you want the quantized weights to stay on the GPU.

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
  --backend mlx \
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

MPS takes token ids. It does not ship a tokenizer; text prompts stay on the MLX backend. Point `--model` at the K-quant
GGUF from `staccs/Qwen3-32B-lecore-GGUF` after you download it:

```sh
python3 -m tensorfold_backends generate \
  --backend mps \
  --model /path/to/Qwen3-32B-lecore-mix.gguf \
  --tokens 151644,872,198 \
  --max-tokens 16 \
  --device mps
```

`--device cpu` runs the same dequant and the NumPy Qwen3 forward. That is the path the unit tests exercise.

## Tests

```sh
python3 -m unittest discover -s python/tensorfold_backends/tests -v
```

The quant, fit, ranking, and refusal tests need only the standard library. GGUF and fallback tests skip when numpy
is missing. Tests that would talk to MLX or MPS skip, or assert `BackendUnavailable`, when those runtimes are absent.
Root `pytest` collects the same files; without numpy the GGUF tests skip rather than error at import.

## What was not run

This implementation was checked on Linux with CPython 3.12 and numpy. It did not import `mlx` or `mlx-lm`, did not
open the Hugging Face checkpoints, and did not allocate an MPS tensor. Nothing here is a token match against
`mlx_lm.generate`, a speed receipt, or a result for any Apple chip. A run on the M3 Pro is still required before
these commands are treated as qualified.
