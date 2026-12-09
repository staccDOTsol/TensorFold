# llama.cpp GGML_HIP for gfx1151. Quantized GGUF only; the image does not fetch weights.
ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:7.2.4
FROM ${ROCM_IMAGE}
ARG LLAMA_TAG=b13095
ARG GPU_TARGETS=gfx1151
ENV GPU_TARGETS=${GPU_TARGETS}
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake ninja-build ca-certificates hipblas-dev rocblas-dev \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /opt/llama.cpp
RUN git clone --depth 1 --branch ${LLAMA_TAG} https://github.com/ggml-org/llama.cpp .
RUN cmake -S . -B build-hip -G Ninja \
        -DGGML_HIP=ON \
        -DGPU_TARGETS=${GPU_TARGETS} \
        -DCMAKE_BUILD_TYPE=Release \
        -DGGML_NATIVE=OFF \
        -DLLAMA_CURL=OFF \
        -DCMAKE_PREFIX_PATH=/opt/rocm \
    && cmake --build build-hip --parallel \
    && find build-hip -type f \( -name 'libggml-hip.so' -o -name 'ggml-hip.so' \) -print -quit | grep -q .
ENV PATH=/opt/llama.cpp/build-hip/bin:${PATH}
ENTRYPOINT ["llama-cli"]
CMD ["--version"]
