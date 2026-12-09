# AMD Inkling 2 Mini: original runtime vs TensorFold

One Radeon 8060S GPU, not a multi-GPU or frontier result. Every worker serves the same abliterated Huihui Inkling 2 Mini IQ4_NL GGUF. TensorFold repacks those weights for its Vulkan kernels; identical input bytes do not imply identical runtime precision or output tokens.

Checkpoint SHA-256: **A4A64857B9E4AE2519DE6C8349B162894B9B623C35453399F729818602B13EC3**.

The routed workers passed synthetic Goose tool-call round trips, including tool result and final visible answer. The capacity tests below measure token delivery, not answer quality. They include generated reasoning tokens reported by usage; visible-token TTFT excludes reasoning. Timing is client wall time per level, not a device decode-only measurement.

| Test | In flight | Completed | Failures | Stable aggregate gen tok/s | TTFT p50 (s) | TTFT p95 (s) |
|---|---:|---:|---:|---:|---:|---:|
| 192-token routed pilot | 1 | 0/5 | 5 | not stable | — | — |
| Original runtime, direct | 1 | 5/5 | 0 | 16.93 | 15.46 | 16.36 |
| Original runtime, direct | 2 | 10/10 | 0 | 27.53 | 21.01 | 23.37 |
| TensorFold, direct | 1 | 5/5 | 0 | 54.04 | 5.00 | 5.01 |
| TensorFold, two-worker router | 1 | 5/5 | 0 | 56.56 | 4.83 | 4.86 |
| TensorFold, two-worker router | 2 | 10/10 | 0 | 68.08 | 7.98 | 7.99 |
| TensorFold, two-worker router | 4 | 2/20 | 18 | not stable | 7.98 | 7.99 |
| TensorFold, three-worker experiment | 1 | 5/5 | 0 | 55.63 | 4.86 | 4.90 |
| TensorFold, three-worker experiment | 2 | 5/10 | 5 | not stable | 8.12 | 8.15 |
| TensorFold, three workers with busy-safe health checks | 1 | 5/5 | 0 | 55.81 | 4.85 | 4.89 |
| TensorFold, three workers with busy-safe health checks | 2 | 10/10 | 0 | 66.71 | 8.12 | 8.20 |
| TensorFold, three workers with busy-safe health checks | 3 | 15/15 | 0 | 65.70 | 12.18 | 15.68 |
| TensorFold, three workers with busy-safe health checks | 4 | 3/20 | 17 | not stable | 12.08 | 12.11 |

Stability requires every request at the level to stream visible output, finish, and report generated token usage. The 192-token pilot is retained because its budget expired during reasoning. Higher admission attempts are retained even when they return 503. The original can batch two slots in one process; TensorFold’s tested routes use separate processes, one slot each. Both use the same physical GPU.

## Every run and its knobs

### 192-token routed pilot

Run timestamp: 2026-12-09T19:27:49.774085+00:00. Workload: “Write a numbered list of twenty distinct ordinary household objects, with one short sentence about each. Continue until you have listed all twenty.”

Max output 192; temperature 0; top-p 1; seed 42; streamed usage requested. All loads were local; processes were warm before the sweeps.

Runtime knobs:

- backend: TensorFold Vulkan
- cache: warm process, default prefix cache
- checkpoint: Huihui-Inkling-2-Mini-abliterated IQ4_NL GGUF
- checkpoint_bytes: 17627940896
- ctx: 4096
- draft: False
- effort_template: 1
- executable_sha256: 10cc9c10c2cdaae1d5ce6accc773c483a68b9ad04f0e479e5a4f077d3ead40ef
- gpu: Radeon 8060S
- per_worker_concurrency: 1
- runtime_pack: TensorFold Vulkan repack; not a native IQ4_NL compute claim
- vram_reserve_mib: [4096, 8192]
- wmma: True
- workers: 2

| In flight / request | Lane | HTTP | Prompt tokens | Generated | Cached prompt | Visible TTFT (s) | Wall (s) | End / error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1/1 | inkling2-mini-ablit | 200 | 42 | 192 | 0 | — | 3.45 | no visible output or incomplete stream |
| 1/2 | inkling2-mini-ablit | 200 | 42 | 192 | 0 | — | 3.50 | no visible output or incomplete stream |
| 1/3 | inkling2-mini-ablit | 200 | 42 | 192 | 0 | — | 3.49 | no visible output or incomplete stream |
| 1/4 | inkling2-mini-ablit | 200 | 42 | 192 | 0 | — | 3.51 | no visible output or incomplete stream |
| 1/5 | inkling2-mini-ablit | 200 | 42 | 192 | 0 | — | 3.48 | no visible output or incomplete stream |

### Original runtime, direct

Run timestamp: 2026-12-09T19:30:50.670379+00:00. Workload: “Print the integers 1 through 100 separated by commas. Start immediately with 1. Do not explain.”

Max output 384; temperature 0; top-p 1; seed 42; streamed usage requested. All loads were local; processes were warm before the sweeps.

Runtime knobs:

- backend: original llama-server Vulkan
- build: 12600 / 29b52d398
- cache: warm process, default slot cache
- checkpoint: same Huihui Inkling 2 Mini abliteration IQ4_NL GGUF
- checkpoint_sha256: A4A64857B9E4AE2519DE6C8349B162894B9B623C35453399F729818602B13EC3
- context_per_slot_expected: 4096
- context_total: 8192
- contexts: 2
- device: Vulkan0
- draft: False
- exe_sha256: 0F8EC28998AC8F3EB2648D6432EF176817C44E6E81AA5D54EC95D331E76EF781
- fit: on
- flash_attn: on
- gpu: Radeon 8060S Vulkan0
- n_gpu_layers: all
- reserve_mib: 8192

| In flight / request | Lane | HTTP | Prompt tokens | Generated | Cached prompt | Visible TTFT (s) | Wall (s) | End / error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1/1 | inkling-base | 200 | 38 | 384 | 0 | 16.36 | 23.28 | length |
| 1/2 | inkling-base | 200 | 38 | 384 | 34 | 15.64 | 22.74 | length |
| 1/3 | inkling-base | 200 | 38 | 384 | 34 | 15.46 | 22.71 | length |
| 1/4 | inkling-base | 200 | 38 | 384 | 34 | 15.39 | 22.30 | length |
| 1/5 | inkling-base | 200 | 38 | 384 | 34 | 15.25 | 22.33 | length |
| 2/1 | inkling-base | 200 | 38 | 384 | 0 | 23.37 | 29.03 | length |
| 2/2 | inkling-base | 200 | 38 | 384 | 34 | 20.17 | 28.78 | length |
| 2/3 | inkling-base | 200 | 38 | 384 | 34 | 19.33 | 27.50 | length |
| 2/4 | inkling-base | 200 | 38 | 384 | 34 | 21.84 | 27.50 | length |
| 2/5 | inkling-base | 200 | 38 | 384 | 34 | 19.34 | 27.47 | length |
| 2/6 | inkling-base | 200 | 38 | 384 | 34 | 21.87 | 27.45 | length |
| 2/7 | inkling-base | 200 | 38 | 384 | 34 | 19.46 | 27.72 | length |
| 2/8 | inkling-base | 200 | 38 | 384 | 34 | 22.03 | 27.72 | length |
| 2/9 | inkling-base | 200 | 38 | 384 | 34 | 19.60 | 27.86 | length |
| 2/10 | inkling-base | 200 | 38 | 384 | 34 | 22.15 | 27.76 | length |

### TensorFold, direct

Run timestamp: 2026-12-09T19:35:06.178537+00:00. Workload: “Print the integers 1 through 100 separated by commas. Start immediately with 1. Do not explain.”

Max output 384; temperature 0; top-p 1; seed 42; streamed usage requested. All loads were local; processes were warm before the sweeps.

Runtime knobs:

- backend: TensorFold Vulkan
- cache: warm process, default prefix cache
- checkpoint: Huihui-Inkling-2-Mini-abliterated IQ4_NL GGUF
- checkpoint_bytes: 17627940896
- checkpoint_sha256: A4A64857B9E4AE2519DE6C8349B162894B9B623C35453399F729818602B13EC3
- ctx: 4096
- draft: False
- effort_template: 1
- executable_sha256: 10cc9c10c2cdaae1d5ce6accc773c483a68b9ad04f0e479e5a4f077d3ead40ef
- gpu: Radeon 8060S
- per_worker_concurrency: 1
- runtime_pack: TensorFold Vulkan repack; not a native IQ4_NL compute claim
- vram_reserve_mib: [4096]
- wmma: True
- workers: 1

| In flight / request | Lane | HTTP | Prompt tokens | Generated | Cached prompt | Visible TTFT (s) | Wall (s) | End / error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 5.01 | 7.07 | length |
| 1/2 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.94 | 7.02 | length |
| 1/3 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 5.00 | 7.07 | length |
| 1/4 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 5.01 | 7.30 | length |
| 1/5 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 5.00 | 7.08 | length |

### TensorFold, two-worker router

Run timestamp: 2026-12-09T19:28:24.398865+00:00. Workload: “Print the integers 1 through 100 separated by commas. Start immediately with 1. Do not explain.”

Max output 384; temperature 0; top-p 1; seed 42; streamed usage requested. All loads were local; processes were warm before the sweeps.

Runtime knobs:

- backend: TensorFold Vulkan
- cache: warm process, default prefix cache
- checkpoint: Huihui-Inkling-2-Mini-abliterated IQ4_NL GGUF
- checkpoint_bytes: 17627940896
- ctx: 4096
- draft: False
- effort_template: 1
- executable_sha256: 10cc9c10c2cdaae1d5ce6accc773c483a68b9ad04f0e479e5a4f077d3ead40ef
- gpu: Radeon 8060S
- per_worker_concurrency: 1
- runtime_pack: TensorFold Vulkan repack; not a native IQ4_NL compute claim
- vram_reserve_mib: [4096, 8192]
- wmma: True
- workers: 2

| In flight / request | Lane | HTTP | Prompt tokens | Generated | Cached prompt | Visible TTFT (s) | Wall (s) | End / error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.70 | 6.68 | length |
| 1/2 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.83 | 6.81 | length |
| 1/3 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.86 | 6.86 | length |
| 1/4 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.79 | 6.78 | length |
| 1/5 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.84 | 6.82 | length |
| 2/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 7.99 | 11.29 | length |
| 2/2 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 7.98 | 11.29 | length |
| 2/3 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 7.98 | 11.29 | length |
| 2/4 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 7.99 | 11.29 | length |
| 2/5 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 7.96 | 11.25 | length |
| 2/6 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 7.98 | 11.27 | length |
| 2/7 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 7.96 | 11.26 | length |
| 2/8 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 7.95 | 11.24 | length |
| 2/9 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 7.98 | 11.31 | length |
| 2/10 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 7.98 | 11.30 | length |
| 4/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 7.98 | 11.29 | length |
| 4/2 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 7.99 | 11.29 | length |
| 4/3 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/4 | — | 503 | — | — | — | — | 0.01 | admission rejected |
| 4/5 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/6 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/7 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/8 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/9 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/10 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/11 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/12 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/13 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/14 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/15 | — | 503 | — | — | — | — | 0.02 | admission rejected |
| 4/16 | — | 503 | — | — | — | — | 0.02 | admission rejected |
| 4/17 | — | 503 | — | — | — | — | 0.02 | admission rejected |
| 4/18 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/19 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/20 | — | 503 | — | — | — | — | 0.00 | admission rejected |

### TensorFold, three-worker experiment

Run timestamp: 2026-12-09T19:36:25.859781+00:00. Workload: “Print the integers 1 through 100 separated by commas. Start immediately with 1. Do not explain.”

Max output 384; temperature 0; top-p 1; seed 42; streamed usage requested. All loads were local; processes were warm before the sweeps.

Runtime knobs:

- backend: TensorFold Vulkan
- cache: warm process, default prefix cache
- checkpoint: Huihui-Inkling-2-Mini-abliterated IQ4_NL GGUF
- checkpoint_bytes: 17627940896
- checkpoint_sha256: A4A64857B9E4AE2519DE6C8349B162894B9B623C35453399F729818602B13EC3
- ctx: 4096
- draft: False
- effort_template: 1
- executable_sha256: 10cc9c10c2cdaae1d5ce6accc773c483a68b9ad04f0e479e5a4f077d3ead40ef
- gpu: Radeon 8060S
- per_worker_concurrency: 1
- runtime_pack: TensorFold Vulkan repack; not a native IQ4_NL compute claim
- vram_reserve_mib: [4096, 8192, 12288]
- wmma: True
- workers: 3

| In flight / request | Lane | HTTP | Prompt tokens | Generated | Cached prompt | Visible TTFT (s) | Wall (s) | End / error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.85 | 6.88 | length |
| 1/2 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.88 | 6.95 | length |
| 1/3 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.90 | 6.91 | length |
| 1/4 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.84 | 6.85 | length |
| 1/5 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.86 | 6.91 | length |
| 2/1 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.13 | 11.51 | length |
| 2/2 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.10 | 11.47 | length |
| 2/3 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.12 | 11.52 | length |
| 2/4 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.15 | 11.57 | length |
| 2/5 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 4.92 | 7.04 | length |
| 2/6 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 2/7 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 2/8 | — | 503 | — | — | — | — | 0.01 | admission rejected |
| 2/9 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 2/10 | — | 503 | — | — | — | — | 0.00 | admission rejected |

### TensorFold, three workers with busy-safe health checks

Run timestamp: 2026-12-09T19:38:16.962492+00:00. Workload: “Print the integers 1 through 100 separated by commas. Start immediately with 1. Do not explain.”

Max output 384; temperature 0; top-p 1; seed 42; streamed usage requested. All loads were local; processes were warm before the sweeps.

Runtime knobs:

- backend: TensorFold Vulkan
- cache: warm process, default prefix cache
- checkpoint: Huihui-Inkling-2-Mini-abliterated IQ4_NL GGUF
- checkpoint_bytes: 17627940896
- checkpoint_sha256: A4A64857B9E4AE2519DE6C8349B162894B9B623C35453399F729818602B13EC3
- ctx: 4096
- draft: False
- effort_template: 1
- executable_sha256: 10cc9c10c2cdaae1d5ce6accc773c483a68b9ad04f0e479e5a4f077d3ead40ef
- gpu: Radeon 8060S
- per_worker_concurrency: 1
- router_health: verifies PID, hash and loopback continuously; defers HTTP health probe on active worker
- runtime_pack: TensorFold Vulkan repack; not a native IQ4_NL compute claim
- vram_reserve_mib: [4096, 8192, 12288]
- wmma: True
- workers: 3

| In flight / request | Lane | HTTP | Prompt tokens | Generated | Cached prompt | Visible TTFT (s) | Wall (s) | End / error |
|---|---|---:|---:|---:|---:|---:|---:|---|
| 1/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.89 | 6.93 | length |
| 1/2 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.85 | 6.86 | length |
| 1/3 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.82 | 6.84 | length |
| 1/4 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.89 | 6.90 | length |
| 1/5 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 4.84 | 6.87 | length |
| 2/1 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.09 | 11.50 | length |
| 2/2 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.08 | 11.47 | length |
| 2/3 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.16 | 11.52 | length |
| 2/4 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.17 | 11.53 | length |
| 2/5 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.13 | 11.50 | length |
| 2/6 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.11 | 11.49 | length |
| 2/7 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.08 | 11.43 | length |
| 2/8 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.09 | 11.45 | length |
| 2/9 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 8.20 | 11.62 | length |
| 2/10 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 8.18 | 11.59 | length |
| 3/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 12.17 | 17.22 | length |
| 3/2 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 12.16 | 17.18 | length |
| 3/3 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 12.21 | 17.23 | length |
| 3/4 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 12.20 | 17.13 | length |
| 3/5 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 12.21 | 17.13 | length |
| 3/6 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 12.20 | 17.15 | length |
| 3/7 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 12.21 | 17.16 | length |
| 3/8 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 12.18 | 17.13 | length |
| 3/9 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 12.15 | 17.10 | length |
| 3/10 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 12.07 | 17.03 | length |
| 3/11 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 13.94 | 18.92 | length |
| 3/12 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 15.68 | 20.79 | length |
| 3/13 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 12.15 | 17.11 | length |
| 3/14 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 12.15 | 16.54 | length |
| 3/15 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 12.08 | 15.41 | length |
| 4/1 | inkling2-mini-ablit | 200 | 38 | 384 | 0 | 12.08 | 17.05 | length |
| 4/2 | inkling2-mini-ablit-2 | 200 | 38 | 384 | 0 | 12.11 | 17.07 | length |
| 4/3 | inkling2-mini-ablit-3 | 200 | 38 | 384 | 0 | 12.07 | 17.04 | length |
| 4/4 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/5 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/6 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/7 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/8 | — | 503 | — | — | — | — | 0.01 | admission rejected |
| 4/9 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/10 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/11 | — | 503 | — | — | — | — | 0.01 | admission rejected |
| 4/12 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/13 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/14 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/15 | — | 503 | — | — | — | — | 0.01 | admission rejected |
| 4/16 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/17 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/18 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/19 | — | 503 | — | — | — | — | 0.00 | admission rejected |
| 4/20 | — | 503 | — | — | — | — | 0.00 | admission rejected |

This does not benchmark QWork, Leanify enforcement, 594B Inkling 2 Small, or Metal. The tested checkpoint is not automatically the weight file in another model card.

<!-- long-context-addendum:start -->
## Long-context prefill chunk sweep

Largest verified synthetic exact-recall input: **247,560 prompt tokens**. Configured ceiling for that run was **262,144** including output; a configured limit is not a verified input length. The selected prefill chunk was **8,192** on the matched ~13.5K-token workload.

One isolated TensorFold Vulkan worker on the same Radeon 8060S and same Huihui abliterated input as above, with two idle short replicas retained. Configured device reserve: 12,288 MiB. One request at a time, no draft. Greedy, seed 42, top-p 1, 192 output tokens max, thinking budget 48. Each synthetic prompt uses a new early marker; cached token usage is explicitly reported. This measures exact recall on a controlled filler prompt, not broad long-context quality, and changes prefill batching, not multi-request decode batching.

| Run | Build behavior | Prefill chunk | Filler items | Actual prompt | Generated | Cached | Uncached prefill t/s | Decode t/s | Wall s | Result |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| context-sweep-2048 | original-growth | 2048 | 12000 | 13547 | 60 | 0 | 1783.54 | 44.90 | 8.92 | exact marker recovered (HTTP 200) |
| context-sweep-2048 | original-growth | 2048 | 30000 | 33804 | 60 | 0 | 1461.93 | 4.90 | 35.28 | exact marker recovered (HTTP 200) |
| context-sweep-2048 | original-growth | 2048 | 60000 | 67554 | 60 | 0 | 1282.87 | 3.10 | 72.08 | exact marker recovered (HTTP 200) |
| context-sweep-2048 | original-growth | 2048 | 120000 | — | — | — | — | — | 0.06 | request or exact recall failed (HTTP 400) |
| context-sweep-4096 | original-growth | 4096 | 12000 | 13547 | 60 | 0 | 1725.98 | 45.40 | 9.16 | exact marker recovered (HTTP 200) |
| context-sweep-4096 | original-growth | 4096 | 30000 | 33804 | 60 | 0 | 1532.47 | 4.90 | 34.40 | exact marker recovered (HTTP 200) |
| context-sweep-8192 | original-growth | 8192 | 12000 | 13547 | 60 | 0 | 1812.89 | 45.40 | 8.79 | exact marker recovered (HTTP 200) |
| context-sweep-8192 | original-growth | 8192 | 30000 | 33804 | 60 | 0 | 1554.11 | 4.90 | 33.88 | exact marker recovered (HTTP 200) |
| context-sweep-reserve-8192 | one-reservation-per-turn | 8192 | 30000 | 33804 | 60 | 0 | 1618.16 | 39.70 | 22.60 | exact marker recovered (HTTP 200) |
| context-sweep-reserve-8192 | one-reservation-per-turn | 8192 | 60000 | 67554 | 60 | 0 | 1355.04 | 32.60 | 51.97 | exact marker recovered (HTTP 200) |
| context-sweep-reserve-8192 | one-reservation-per-turn | 8192 | 115000 | 129427 | 60 | 0 | 1040.07 | 24.60 | 127.32 | exact marker recovered (HTTP 200) |
| context-sweep-reserve-8192 | one-reservation-per-turn | 8192 | 150000 | 168793 | 60 | 0 | 880.31 | 21.20 | 195.19 | exact marker recovered (HTTP 200) |
| context-sweep-reserve-8192 | one-reservation-per-turn | 8192 | 220000 | 247560 | 60 | 0 | 686.74 | 16.70 | 365.00 | exact marker recovered (HTTP 200) |
| context-sweep-selected-8192 | original-growth | 8192 | 60000 | 67554 | 60 | 0 | 1361.05 | 3.10 | 69.05 | exact marker recovered (HTTP 200) |
| context-sweep-selected-8192 | original-growth | 8192 | 115000 | 129427 | 60 | 0 | 1041.35 | 2.00 | 154.64 | exact marker recovered (HTTP 200) |

<!-- long-context-addendum:end -->

<!-- mixed-stream-addendum:start -->
## Short streaming bursts with a long request in flight

Isolated loopback prototypes with the same verified AMD workers and synthetic short requests. Two waves per idle level, one per measured mixed level. The queue is bounded to 1.5 seconds; it does not add model slots. Short requests use 96 max output tokens, greedy sampling, and equivalent prompts with differing early benchmark markers to reduce cross-run prefix reuse. TTFT is first visible SSE content, not headers or reasoning. Percentiles exclude failed requests; compare them alongside completion counts. Throughput is the median of wave-level generated tokens divided by wall time (not sum of individual decode rates). Small samples are not a production SLO.

| Topology | Offered simultaneously | Completed | HTTP 503 | Visible TTFT p50 (s) | Visible TTFT p95 (s) | Aggregate generated tok/s |
|---|---:|---:|---:|---:|---:|---:|
| immediate-2 | 1 | 2/2 | 0 | 1.05 | 1.09 | 53.11 |
| immediate-2 | 2 | 4/4 | 0 | 1.70 | 1.71 | 66.97 |
| immediate-2 | 3 | 4/6 | 2 | 1.71 | 1.71 | 66.02 |
| immediate-2 | 4 | 4/8 | 4 | 1.76 | 1.77 | 64.89 |
| immediate-2 | 6 | 4/12 | 8 | 1.70 | 1.70 | 66.88 |
| immediate-2 | 8 | 4/16 | 12 | 1.71 | 1.71 | 66.56 |
| queued-1 | 1 | 2/2 | 0 | 1.02 | 1.02 | 55.49 |
| queued-1 | 2 | 2/4 | 2 | 1.03 | 1.04 | 55.19 |
| queued-1 | 3 | 2/6 | 4 | 1.02 | 1.02 | 55.51 |
| queued-1 | 4 | 2/8 | 6 | 1.03 | 1.03 | 54.79 |
| queued-1 | 6 | 2/12 | 10 | 1.05 | 1.06 | 53.76 |
| queued-1 | 8 | 3/16 | 13 | 1.04 | 2.76 | 54.88 |
| queued-2 | 1 | 2/2 | 0 | 1.02 | 1.03 | 55.03 |
| queued-2 | 2 | 4/4 | 0 | 1.72 | 1.74 | 66.07 |
| queued-2 | 3 | 4/6 | 2 | 1.74 | 1.74 | 65.81 |
| queued-2 | 4 | 4/8 | 4 | 1.75 | 1.77 | 64.86 |
| queued-2 | 6 | 4/12 | 8 | 1.77 | 1.78 | 64.79 |
| queued-2 | 8 | 4/16 | 12 | 1.76 | 1.77 | 64.38 |
| queued-2 + active long lane | 1 | 1/1 | 0 | 3.22 | 3.22 | 17.37 |
| queued-2 + active long lane | 2 | 2/2 | 0 | 4.21 | 4.22 | 26.35 |
| queued-2 + active long lane | 3 | 2/3 | 1 | 4.42 | 4.42 | 25.95 |
| queued-2 + active long lane | 4 | 2/4 | 2 | 4.68 | 4.68 | 24.44 |
| queued-2 + active long lane | 6 | 2/6 | 4 | 4.80 | 4.80 | 23.88 |
| queued-2 + active long lane | 8 | 2/8 | 6 | 4.64 | 4.64 | 24.67 |

Concurrent long stream: HTTP 200, 67535 input tokens, 0 cached tokens, first visible text in 75.14 s, 31.70 decode tok/s, exact early-label recall: True.

This used synthetic traffic and a direct loopback long lane, not Buzz Desktop or a multi-request decode-batching feature. No live provider or router was changed.

<!-- mixed-stream-addendum:end -->

<!-- queue-budget-v2:start -->
## Queue budget on the two short workers (v2)

The short pair was tested without a concurrent long request. Two synthetic waves per cell, 96 output tokens maximum, with unchanged GPU workers. P95 is for completed requests only. A longer queue changes admission, not simultaneous generation. A separate TCP test confirmed a client disconnected while waiting was not forwarded. This is a candidate, not a live Buzz deployment.

| Queue max (s) | Simultaneous requests offered | Completed | HTTP 503 | First visible text p95 (s) | Median aggregate generated tok/s |
|---:|---:|---:|---:|---:|---:|
| 1.5 | 2 | 4/4 | 0 | 1.77 | 64.53 |
| 1.5 | 3 | 4/6 | 2 | 1.81 | 64.07 |
| 1.5 | 4 | 4/8 | 4 | 1.79 | 64.33 |
| 1.5 | 6 | 4/12 | 8 | 1.80 | 64.12 |
| 1.5 | 8 | 4/16 | 12 | 1.78 | 64.53 |
| 3.0 | 2 | 4/4 | 0 | 1.83 | 63.82 |
| 3.0 | 3 | 6/6 | 0 | 4.04 | 60.18 |
| 3.0 | 4 | 8/8 | 0 | 4.78 | 64.05 |
| 3.0 | 6 | 8/12 | 4 | 4.79 | 64.31 |
| 3.0 | 8 | 8/16 | 8 | 4.77 | 64.44 |
| 5.0 | 2 | 4/4 | 0 | 1.79 | 64.34 |
| 5.0 | 3 | 6/6 | 0 | 4.11 | 59.67 |
| 5.0 | 4 | 8/8 | 0 | 4.84 | 63.47 |
| 5.0 | 6 | 8/12 | 4 | 4.86 | 63.76 |
| 5.0 | 8 | 8/16 | 8 | 4.78 | 64.29 |

For these bursts, 3 seconds is the useful knee: four offered requests went from four completions out of eight attempts at 1.5 seconds to eight out of eight, without a material goodput change. Five seconds did not improve completion count at any tested level. This does not measure the 3-second budget while a long prefill shares the GPU.

<!-- queue-budget-v2:end -->

<!-- mixed-three-second:start -->
## Three-second queue during cold long prefill

Same two short workers, a separate cold long stream on the same GPU, synthetic streaming prompts, no live router change. Compare with the previous 1.5-second mixed run as separate samples, not identical concurrent GPU conditions.

| Offered short streams | Completed | HTTP 503 | First visible text p95 (s) | Aggregate short tok/s | Long still in flight at burst end |
|---:|---:|---:|---:|---:|---|
| 2 | 2/2 | 0 | 3.35 | 33.14 | True |
| 3 | 2/3 | 1 | 3.65 | 30.38 | True |
| 4 | 2/4 | 2 | 3.59 | 31.21 | True |
| 4 | 2/4 | 2 | 4.01 | 29.06 | True |
| 6 | 2/6 | 4 | 4.10 | 28.22 | True |
| 8 | 2/8 | 6 | 3.99 | 27.81 | True |

Long input: 67535, cached 0, visible first text 64.64 s, decode 32.20 tok/s, exact recall True.

<!-- mixed-three-second:end -->
