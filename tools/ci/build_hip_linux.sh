#!/usr/bin/env bash
# Compile the gfx1151 HIP backend and llama.cpp GGML_HIP. CPU tests only; no weights are fetched.
set -euo pipefail

ROOT=$(cd "$(dirname "$0")/../.." && pwd)
cd "$ROOT"
GPU_TARGETS=${GPU_TARGETS:-${AMDGPU_TARGETS:-gfx1151}}
LLAMA_TAG=${LLAMA_TAG:-b13095}
export DEBIAN_FRONTEND=noninteractive
export CCACHE_DIR=${CCACHE_DIR:-/tmp/ccache}
export CCACHE_MAXSIZE=${CCACHE_MAXSIZE:-2G}
mkdir -p "$CCACHE_DIR" "$ROOT/dist/linux"

apt-get update
apt-get install -y --no-install-recommends \
  ca-certificates curl xz-utils git cmake ninja-build ccache python3 build-essential gnupg

if [[ ! -x /opt/rocm/bin/hipcc ]] && ! command -v hipcc >/dev/null 2>&1; then
  install -d /etc/apt/keyrings
  curl -fsSL https://repo.radeon.com/rocm/rocm.gpg.key | gpg --dearmor -o /etc/apt/keyrings/rocm.gpg
  echo "deb [arch=amd64 signed-by=/etc/apt/keyrings/rocm.gpg] https://repo.radeon.com/rocm/apt/7.2.4 noble main" \
    > /etc/apt/sources.list.d/rocm.list
  apt-get update
  apt-get install -y hipcc rocm-hip-runtime-dev rocm-llvm
fi
apt-get install -y --no-install-recommends hipblas-dev rocblas-dev

if [[ -x /opt/rocm/bin/hipcc ]]; then
  HIPCC=/opt/rocm/bin/hipcc
else
  HIPCC=$(command -v hipcc)
fi
export PATH="$(dirname "$HIPCC"):$PATH"
export ROCM_PATH=${ROCM_PATH:-/opt/rocm}

ZIG_VERSION=$(tr -d '[:space:]' < "$ROOT/.zig-version")
if ! command -v zig >/dev/null 2>&1 || [[ "$(zig version)" != "$ZIG_VERSION" ]]; then
  curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
    | tar -xJ -C /opt
  ln -sfn "/opt/zig-x86_64-linux-${ZIG_VERSION}/zig" /usr/local/bin/zig
fi

echo "hipcc $($HIPCC --version | head -n 1) arch ${GPU_TARGETS}"
zig build native-hip -Dhip=true -Dhip-arch="$GPU_TARGETS" -Dhipcc="$HIPCC" -Doptimize=ReleaseFast
mkdir -p "$ROOT/dist/linux/tensorfold"
cp -a "$ROOT/zig-out/native-hip/bin/." "$ROOT/dist/linux/tensorfold/"

src=/tmp/llama.cpp
rm -rf "$src"
git clone --depth 1 --branch "$LLAMA_TAG" https://github.com/ggml-org/llama.cpp "$src"
cmake -S "$src" -B "$src/build-hip" -G Ninja \
  -DGGML_HIP=ON \
  -DGPU_TARGETS="$GPU_TARGETS" \
  -DCMAKE_BUILD_TYPE=Release \
  -DGGML_NATIVE=OFF \
  -DLLAMA_CURL=OFF \
  -DCMAKE_PREFIX_PATH=/opt/rocm \
  -DLLAMA_BUILD_TESTS=ON \
  -DCMAKE_C_COMPILER_LAUNCHER=ccache \
  -DCMAKE_CXX_COMPILER_LAUNCHER=ccache \
  -DCMAKE_HIP_COMPILER_LAUNCHER=ccache
cmake --build "$src/build-hip" --parallel
mkdir -p "$ROOT/dist/linux/llama"
find "$src/build-hip" -type f \( -name 'libggml-hip.so' -o -name 'ggml-hip.so' -o -name 'libggml-hip.so.*' \
  -o -name 'llama-cli' -o -name 'llama-server' -o -name 'llama-quantize' -o -name 'llama-bench' \) \
  -exec cp -a {} "$ROOT/dist/linux/llama/" \;
so=$(find "$src/build-hip" -type f \( -name 'libggml-hip.so' -o -name 'ggml-hip.so' \) -print -quit)
test -n "$so"
cli=$(find "$ROOT/dist/linux/llama" -type f -name llama-cli -print -quit)
test -n "$cli"
"$cli" --version
n=0
while IFS= read -r testbin; do
  "$testbin"
  n=$((n + 1))
  if [[ "$n" -ge 3 ]]; then
    break
  fi
done < <(find "$src/build-hip" -type f -name 'test-tokenizer*' -executable | sort)
ccache -s || true

if [[ -n "${HOST_UID:-}" ]]; then
  chown -R "${HOST_UID}:${HOST_GID:-$HOST_UID}" "$ROOT/dist" "$CCACHE_DIR" || true
fi
