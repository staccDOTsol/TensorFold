# TensorFold HIP server for gfx1151 on ROCm 7.x. Quantized checkpoints only; this image fetches no weights.
# The repo-root .dockerignore hides sources from the CUDA release image. Build from a context that still
# has them: git archive HEAD | tar -C /tmp/tf-ctx -xf - && rm /tmp/tf-ctx/.dockerignore
ARG ROCM_IMAGE=rocm/dev-ubuntu-24.04:7.2.4
FROM ${ROCM_IMAGE}
ARG HIP_ARCH=gfx1151
ENV AMDGPU_TARGETS=${HIP_ARCH}
RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates curl xz-utils \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /src
COPY . .
RUN ZIG_VERSION=$(tr -d '[:space:]' < .zig-version) \
    && curl -fsSL "https://ziglang.org/download/${ZIG_VERSION}/zig-x86_64-linux-${ZIG_VERSION}.tar.xz" \
        | tar -xJ -C /opt \
    && ln -sfn /opt/zig-x86_64-linux-${ZIG_VERSION}/zig /usr/local/bin/zig \
    && zig build native-hip -Dhip=true -Dhip-arch=${HIP_ARCH} -Dhipcc=/opt/rocm/bin/hipcc -Doptimize=ReleaseFast
ENV PATH=/src/zig-out/native-hip/bin:${PATH}
EXPOSE 8080
ENTRYPOINT ["tensorfold-native"]
CMD ["device"]
