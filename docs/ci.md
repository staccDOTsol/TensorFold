# Contributor and PR CI

TensorFold separates fast PR feedback, full No-GPU host builds, and label-triggered hosted checks so external
contributors get quick results on ephemeral GitHub-hosted runners without exposing privileged boxes or secrets.

## 1. Automatic checks on every pull request

All PR workflows run on GitHub-hosted ephemeral runners with `permissions: contents: read` and no secrets:

- **`PR fast checks` (`.github/workflows/pr-fast.yml`):** runs in ~1 minute on every PR (including forks):
  `tools/pr_check.py` (600-line cap, lean diff, import cycles, hygiene warnings), `git diff --check`, CUDA primitive
  and PDL SASS fixture checks, CI tool tests, `zig fmt --check`, and Windows portable-name checks.
- **`No GPU` (`.github/workflows/no-gpu.yml`):** classifies changed paths with `tools/ci_scope.py` so docs-, app-, or
  web-only PRs skip irrelevant Linux jobs, runs parallel `pytest -n auto`, and runs the fast Linux Zig host suite
  (`test test-cuda-host test-host-ci-linux-fast`) on PRs while keeping full `test-host-a`, `zig-b`, Windows, macOS,
  and `release-paths` on `main`, nightly, and manual dispatch. Pushes to `main` let an in-progress run finish to save
  fresh caches, `release-paths` and `zig-macos-dev-tools` deduplicate cache keys by shared-source hash, and each
  `lead/train-*` branch keeps its own concurrency group. Full local CI on the landing train remains the merge gate.
- **Scoped workflows:** `app.yml`, `web.yml`, `pack-compare.yml`, and `runtime-feed-checks.yml` run on matching paths
  and all expose `workflow_dispatch` so fork owners can run them manually on their own fork before opening a PR.

## 2. One-command local CI for contributors

Run the same checks locally before pushing with `tools/ci_local.py`:

```sh
python3 tools/ci_local.py --mode fast                # static, lean, fmt, env_names, fixtures
python3 tools/ci_local.py --mode changed --markdown  # fast + only suites touched vs origin/main
python3 tools/ci_local.py --mode full                # full OS No-GPU host suite
python3 tools/ci_local.py --mode gpu --backend metal # local Metal/CUDA/HIP kernel contract
python3 tools/ci_local.py --mode changed --dry-run   # preview commands without running
```

`--markdown` prints a redacted receipt (home paths, hostnames, and non-loopback IPv4 addresses masked) ready to paste
into the PR template.

## 3. On-demand PR checks via maintainer labels (PR-scoped, hosted runners only)

Maintainers can trigger heavier on-demand checks on any open PR directly from GitHub's PR label sidebar (or via
`gh pr edit <N> --add-label <label>`). No `issue_comment` trigger, PAT, or self-hosted runner is involved:

| Label | Where it runs | What it checks |
| --- | --- | --- |
| `ci:fast` | `ubuntu-24.04` (PR scope) | Fast PR gate on the PR head |
| `ci:full` | `ubuntu-24.04` (PR scope) | Full Linux No-GPU Zig host suite (`test-host-a` + `test-host-b`) |
| `ci:cuda-compile` | `ubuntu-24.04` (PR scope) | Installs `nvcc` + `cuobjdump`, compiles CUDA fatbins/contract images/CLI, runs `check-pdl-loads` |

Security properties of `.github/workflows/pr-ci-labeled.yml`:
- Triggers on `pull_request` (`labeled`, `synchronize`) with `permissions: contents: read`, `persist-credentials: false`,
  zero secrets, and GitHub-hosted `ubuntu-24.04` runners in the PR's own isolated cache scope (PR code cannot write
  `main`'s Actions cache).
- Because GitHub enforces repository label permissions natively, only collaborators with label permission can apply
  `ci:*` labels; once labeled, subsequent pushes re-run the check automatically until the label is removed.

## 4. One-time GitHub repository settings

1. **Fork PR auto-runs (Settings -> Actions -> General -> Fork pull request workflows from outside collaborators):**
   choose *"Require approval for first-time contributors who are new to GitHub"* (safe only while no self-hosted runner
   is attached to the repository).
2. **Optional Actions variables:** `TF_CUDA_APT_VERSION` (default `13-0`) and `TF_CUDA_COMPILE_SMS`
   (default `80,86,89,120,121`) customize `ci:cuda-compile`.
3. **SHA pinning (Settings -> Actions -> General):** every workflow in `.github/workflows/` pins all third-party
   actions by full 40-character commit SHA (enforced by `tools/test_ci_workflow_conditions.py`), so requiring
   full-length commit SHA pinning can be enabled cleanly once this change lands on `main`.

## 5. gfx1151 HIP, images, releases, and the fleet index

Hosted runners have no AMD GPU. `HIP gfx1151` (`.github/workflows/build-hip.yml`) compiles on
`ubuntu-latest` and `windows-latest` for `GPU_TARGETS=gfx1151` and runs CPU unit tests
(`python -m unittest tools.backend.test_registry` and `zig build test-device`). Linux compiles inside
`rocm/dev-ubuntu-24.04:7.2.4`, and falls back to the ROCm 7.2.4 apt repository if that pull fails.
Windows downloads the official HIP SDK 7.2 installer
(`AMD-Software-PRO-Edition-26.Q3-Win11-For-HIP.exe`) and runs it with `-install` (no reboot). llama.cpp is
configured with `GPU_TARGETS` (it ignores `AMDGPU_TARGETS`), Ninja, and ROCm `clang` / `clang++`. The
`Program Files` path is replaced with its 8.3 name or a `C:\rocm72` junction so clang does not split it,
and the build fails unless `ggml-hip.dll` exists. The Zig HIP device compile passes `<rocm>/amdgcn/bitcode`. The hosted image's MSVC 14.52 declares the HIP math comparisons as host and device, and ROCm's Clang 21 declares them as device-only, so that runner records the miss and does not fail the job. `ggml-hip.dll` is still required by the Strix script and by the self-hosted gfx1151 job. The SDK
tree is cached with `actions/cache` on key `hip-sdk-7.2-<os>`, and the installer is cached on
`hip-sdk-installer-7.2-26.Q3`. ccache (Linux) and sccache 0.21.0 (Windows) plus `actions/setup-python`
pip caching cover the repeat builds. llama.cpp tag `b13095` is built with `GGML_HIP=ON`. Artifacts are
`hip-linux` (`libggml-hip.so` and the binaries) and `hip-windows` (`ggml-hip.dll` and the binaries).

The device job is separate and skipped unless the repository variable `HAS_GFX1151_RUNNER` is the
string `true`. It runs on `[self-hosted, windows, gfx1151]`. Pull requests run it only when the head
repository is this repository, so a fork cannot schedule that runner.

`ROCm images` (`.github/workflows/docker.yml`) builds `docker/rocm-runtime.Dockerfile` and
`docker/llama-hip.Dockerfile` with buildx and the GitHub Actions cache. Pull requests build only.
Pushes to `main` and tags `v*` also push, using `GITHUB_TOKEN` (`packages: write`):

- `ghcr.io/staccdotsol/tensorfold-rocm`
- `ghcr.io/staccdotsol/llama-cpp-hip`

`Release` (`.github/workflows/release.yml`) runs on a push to `main`. It waits for the HIP and image
workflows on that commit, then creates GitHub Release `v0.1.<run_number>` with the Windows and Linux
binaries and `image-digests.txt`. The Hugging Face job publishes only the entries in
`publish/manifest.yaml` (initially empty) under the `staccs` namespace. Allowed files are GGUF, lecore
VQ artifacts, and model cards. safetensors, bf16, fp16, and fp32 names are rejected before any upload.

`Fleet index` (`.github/workflows/fleet-index.yml`) runs on pull requests, pushes to `main`, a nightly
schedule, and `workflow_dispatch`. It reads `https://huggingface.co/api/collections?owner=staccs` and
each collection, about one request per second, and scores quantized, tensorfold (the formats in
`tools/backend/registry.py`), and deploy (a quantized GGUF or MLX file plus a model card) as core
layers. The strict job reports and exits 1 when any model is missing a core layer, but the step
stays advisory because `docs/fleet/fleet_baseline.json` records known gaps. The baseline job is
non-blocking and exits 1 only for gaps that are not already in that file.
Reports are uploaded as markdown and CSV and written to the job summary.

### Secrets and variables

| Name | Kind | Used by | Required |
| --- | --- | --- | --- |
| `GITHUB_TOKEN` | automatic token | GHCR push (`packages: write`) and GitHub Releases (`contents: write`) | always present; do not copy it into a file |
| `HF_TOKEN` | secret | `tools/hf_publish.py` and, off pull requests, the fleet index | no; an unset token prints `HF_TOKEN is unset; skipping Hugging Face publish.` and the publish job succeeds. The fleet index runs without it |
| `HAS_GFX1151_RUNNER` | repository variable | `gpu-gfx1151` in `build-hip.yml` | no; set to `true` only when a runner with the labels `self-hosted`, `windows`, and `gfx1151` is attached |

No workflow writes a token into the repository. `HF_TOKEN` is not passed on `pull_request`.
