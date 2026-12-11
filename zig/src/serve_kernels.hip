// TensorFold HIP serving kernels for DeepSeek-V4.1 lecore VQ (gfx1151).
// Compiled at runtime with hipRTC by compile-swa-co.py into a .co.
#include <hip/hip_runtime.h>

// FP8 E4M3 (as stored by the lecore build) to float, exactly as the CPU reference.
__device__ __forceinline__ float tf_fp8(unsigned char b) {
    const unsigned e = (b >> 3) & 15u;
    const unsigned m = b & 7u;
    const float sign = (b >= 128u) ? -1.0f : 1.0f;
    if (e == 15u && m == 7u) return 0.0f;
    if (e == 0u) return sign * (float)m / 512.0f;
    return sign * ldexpf(1.0f + (float)m / 8.0f, (int)e - 7);
}

// Engram gate projection: one thread per output row of a [O=25600, I=6144] FP8 32x32-block matmul.
// w holds 800 blocks of (32 rows x I bytes) followed by 800 blocks of I/32 scale bytes.
// rows is the 24-row bf16 history; output row n takes row n/32 (as the CPU reference).
extern "C" __global__ void tf_ds41_engram_project(
    const unsigned char* w, const unsigned short* rows, const float* lut, float* dense,
    int I, int O) {
    const int n = blockIdx.x * blockDim.x + threadIdx.x;
    if (n >= O) return;
    const int b = n / 32;
    const unsigned char* src = w + (size_t)b * I * 32 + (size_t)(n % 32) * I;
    const unsigned char* sc = w + (size_t)I * O + (size_t)b * (I / 32);
    const unsigned short* row = rows; // one shared 6144-vector for every block (as the CPU reference)
    // fp32 with four partial sums: fp64 is emulated on gfx1151 and was the whole cost.
    float s0 = 0, s1 = 0, s2 = 0, s3 = 0;
    int j = 0;
    for (; j + 3 < I; j += 4) {
        const unsigned m0 = (unsigned)sc[(j + 0) >> 5], m1 = (unsigned)sc[(j + 1) >> 5];
        const unsigned m2 = (unsigned)sc[(j + 2) >> 5], m3 = (unsigned)sc[(j + 3) >> 5];
        const float f0 = m0 == 0u || m0 == 255u ? 0.0f : __builtin_bit_cast(float, m0 << 23);
        const float f1 = m1 == 0u || m1 == 255u ? 0.0f : __builtin_bit_cast(float, m1 << 23);
        const float f2 = m2 == 0u || m2 == 255u ? 0.0f : __builtin_bit_cast(float, m2 << 23);
        const float f3 = m3 == 0u || m3 == 255u ? 0.0f : __builtin_bit_cast(float, m3 << 23);
        const float v0 = __builtin_bit_cast(float, (unsigned)row[j + 0] << 16) * f0;
        const float v1 = __builtin_bit_cast(float, (unsigned)row[j + 1] << 16) * f1;
        const float v2 = __builtin_bit_cast(float, (unsigned)row[j + 2] << 16) * f2;
        const float v3 = __builtin_bit_cast(float, (unsigned)row[j + 3] << 16) * f3;
        s0 += v0 * __ldg(lut + src[j + 0]);
        s1 += v1 * __ldg(lut + src[j + 1]);
        s2 += v2 * __ldg(lut + src[j + 2]);
        s3 += v3 * __ldg(lut + src[j + 3]);
    }
    for (; j < I; ++j) {
        const unsigned e = (unsigned)sc[j >> 5];
        const float mul = e == 0u || e == 255u ? 0.0f : __builtin_bit_cast(float, e << 23);
        s0 += __builtin_bit_cast(float, (unsigned)row[j] << 16) * mul * __ldg(lut + src[j]);
    }
    float sum = (s0 + s1) + (s2 + s3);
    dense[n] = __builtin_bit_cast(float, ((__builtin_bit_cast(unsigned, (float)sum)) + 32767u + (((__builtin_bit_cast(unsigned, (float)sum)) >> 16) & 1u)) & 0xffff0000u);
}

// RMS norm with the checkpoint's bf16 rounding: out[i] = bf16(x[i] * inv * w[i]).
// One block per row; the sum of squares accumulates in double exactly as the CPU does.
extern "C" __global__ void tf_ds41_rms_norm_f32(
    const float* x, const float* w, float* out, int n, float eps) {
    extern __shared__ double part[];
    const int t = threadIdx.x;
    double ss = 0.0;
    for (int i = t; i < n; i += blockDim.x) ss += (double)x[i] * (double)x[i];
    part[t] = ss;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (t < s) part[t] += part[t + s];
        __syncthreads();
    }
    const float inv = (float)(1.0 / sqrt(part[0] / (double)n + (double)eps));
    for (int i = t; i < n; i += blockDim.x) {
        const float v = x[i] * inv * w[i];
        const unsigned bits = __builtin_bit_cast(unsigned, v);
        out[i] = __builtin_bit_cast(float, (bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u);
    }
}

// ----------------------------------------------------------------------------------------------------
// Fused routed-expert gather: gate, up, swiglu and down for all six routed experts in one launch.
// One block per expert, and block e keeps its 2304-value swiglu vector in shared memory, so every
// down row is one thread's single ascending MID-term sum: bit-identical to tf_dsv41_vq_v2_project.
// A block only ever publishes its own rows, and the sixth arrival folds the six down vectors into
// combined[] in tf_dsv41_vq_v2_reduce6's order, so nothing waits on another block (no grid barrier,
// no residency requirement). waddrs is 18 device pointers, expert-major: expert k's gate, up and down
// payload addresses in the bank layout the vq v2 kernels read. tf_g_expert_arrivals lands in .bss, so
// the loader's zero fill starts it at 0; the last block re-arms it for the next launch.
#pragma clang fp contract(off)

#define TF_G_EXPERTS 6
#define TF_G_MAX_H 5120
#define TF_G_MAX_MID 2304
#define TF_G_THREADS 1024

__device__ float tf_g_expert_out[TF_G_EXPERTS * TF_G_MAX_H]; // one down vector per expert
__device__ unsigned int tf_g_expert_arrivals;                // blocks done publishing this launch

// The bf16 payload halves, as the lecore build stores them.
__device__ __forceinline__ float tf_g_load_h(const unsigned char* p) {
    const unsigned short v = p[0] | (unsigned(p[1]) << 8);
    return float(__builtin_bit_cast(_Float16, v));
}
__device__ __forceinline__ float tf_g_round_bf(float f) {
    const unsigned v = __builtin_bit_cast(unsigned, f);
    return __builtin_bit_cast(float, (v + 32767u + ((v >> 16) & 1u)) & 0xffff0000u);
}

// One output row of a vq v2 payload: the same ascending loop and operation order as
// tf_dsv41_vq_v2_project, so the row's f32 sum matches the unfused projection exactly.
__device__ __forceinline__ float tf_g_vq_row(
    const unsigned char* w, unsigned nr, unsigned nc, unsigned r, const float* x) {
    const unsigned nb = nc / 8;
    const unsigned char* ix = w + 32784 + 2 * nr;
    const float g = tf_g_load_h(w + 32784 + 2 * r);
    float sum = 0.0f;
    for (unsigned j = 0; j < nb; ++j) {
        const unsigned b = (r * nb + j) * 11, k = b / 8;
        unsigned v = ix[k] | (unsigned(ix[k + 1]) << 8);
        if ((b & 7) > 5) v |= unsigned(ix[k + 2]) << 16;
        const unsigned woff = 16 + 16 * ((v >> (b & 7)) & 2047);
        for (unsigned i = 0; i < 8; ++i) sum += (tf_g_load_h(w + woff + 2 * i) * g) * x[8 * j + i];
    }
    return sum;
}

// tf_dsv41_vq_v2_swiglu on one pair: same rounding and clamps.
__device__ __forceinline__ float tf_g_swiglu(float g, float u) {
    float a = tf_g_round_bf(g), v = tf_g_round_bf(u);
    a = a > 10.f ? 10.f : a;
    v = v > 10.f ? 10.f : (v < -10.f ? -10.f : v);
    return tf_g_round_bf((a / (1.f + __builtin_expf(-a))) * v);
}

extern "C" __global__ void __launch_bounds__(TF_G_THREADS) tf_ds41_expert_gather6(
    const float* x, const unsigned long long* waddrs, const float* coeff, float* combined, int H, int MID) {
    __shared__ float mid[TF_G_MAX_MID];
    __shared__ int last;
    const unsigned e = blockIdx.x, t = threadIdx.x;
    if (H > TF_G_MAX_H || MID > TF_G_MAX_MID || e >= TF_G_EXPERTS) return;
    const unsigned uh = unsigned(H), um = unsigned(MID);
    if ((uh & 7u) != 0 || (um & 7u) != 0) return;
    const unsigned char* wg = reinterpret_cast<const unsigned char*>(waddrs[3 * e + 0]);
    const unsigned char* wu = reinterpret_cast<const unsigned char*>(waddrs[3 * e + 1]);
    const unsigned char* wd = reinterpret_cast<const unsigned char*>(waddrs[3 * e + 2]);
    // Gate and up, one thread per mid row, then swiglu into shared memory.
    for (unsigned r = t; r < um; r += TF_G_THREADS) {
        const float g = tf_g_vq_row(wg, um, uh, r, x);
        const float u = tf_g_vq_row(wu, um, uh, r, x);
        mid[r] = tf_g_swiglu(g, u);
    }
    __syncthreads();
    // Down, one thread per output row, the whole MID-term sum in that thread's order.
    for (unsigned r = t; r < uh; r += TF_G_THREADS)
        tf_g_expert_out[e * (unsigned)TF_G_MAX_H + r] = tf_g_vq_row(wd, uh, um, r, mid);
    __threadfence();
    __syncthreads();
    if (t == 0) last = (atomicAdd(&tf_g_expert_arrivals, 1u) == (unsigned)(TF_G_EXPERTS - 1));
    __syncthreads();
    if (!last) return;
    __threadfence();
    // The sixth arrival: the weighted sum in reduce6's order, then rearm the counter.
    for (unsigned r = t; r < uh; r += TF_G_THREADS) {
        float sum = tf_g_expert_out[r] * coeff[0];
        for (unsigned i = 1; i < (unsigned)TF_G_EXPERTS; ++i)
            sum += tf_g_expert_out[i * (unsigned)TF_G_MAX_H + r] * coeff[i];
        combined[r] = sum;
    }
    __syncthreads();
    if (t == 0) tf_g_expert_arrivals = 0;
}
// Round a float buffer to bf16 (round-to-nearest-even), in place. The host does this after every
// projection to match the oracle; doing it on the device removes a download/upload pair per layer.
extern "C" __global__ void tf_ds41_round_bf16(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        unsigned b = __float_as_uint(p[i]);
        b = (b + 0x7fffu + ((b >> 16) & 1u)) & 0xffff0000u;
        p[i] = __uint_as_float(b);
    }
}

// Split expert gather: the fused kernel runs one block per expert (6 of 40 CUs). These three passes
// keep the same tf_g_vq_row arithmetic but spread the down projection over gridDim.y chunks per
// expert, so the GPU sees 30 blocks instead of 6.
__device__ float tf_g_expert_mid6[TF_G_EXPERTS * TF_G_MAX_MID];
__device__ float tf_g_expert_out6[TF_G_EXPERTS * TF_G_MAX_H];

extern "C" __global__ void __launch_bounds__(TF_G_THREADS) tf_ds41_expert_gate6(
    const float* x, const unsigned long long* waddrs, float* mid, int H, int MID) {
    const unsigned e = blockIdx.x, t = threadIdx.x;
    if (H > TF_G_MAX_H || MID > TF_G_MAX_MID || e >= TF_G_EXPERTS) return;
    const unsigned uh = unsigned(H), um = unsigned(MID);
    if ((uh & 7u) != 0 || (um & 7u) != 0) return;
    const unsigned char* wg = reinterpret_cast<const unsigned char*>(waddrs[3 * e + 0]);
    const unsigned char* wu = reinterpret_cast<const unsigned char*>(waddrs[3 * e + 1]);
    for (unsigned r = t; r < um; r += TF_G_THREADS) {
        const float g = tf_g_vq_row(wg, um, uh, r, x);
        const float u = tf_g_vq_row(wu, um, uh, r, x);
        mid[e * um + r] = tf_g_swiglu(g, u);
    }
}

extern "C" __global__ void __launch_bounds__(TF_G_THREADS) tf_ds41_expert_down6(
    const unsigned long long* waddrs, const float* mid, float* out6, int H, int MID) {
    const unsigned e = blockIdx.x, c = blockIdx.y, t = threadIdx.x;
    if (H > TF_G_MAX_H || MID > TF_G_MAX_MID || e >= TF_G_EXPERTS) return;
    const unsigned uh = unsigned(H), um = unsigned(MID);
    if ((uh & 7u) != 0 || (um & 7u) != 0) return;
    const unsigned chunks = gridDim.y;
    const unsigned char* wd = reinterpret_cast<const unsigned char*>(waddrs[3 * e + 2]);
    const float* m = mid + e * um;
    const unsigned per = (uh + chunks - 1) / chunks;
    const unsigned r0 = c * per, r1 = (r0 + per < uh) ? (r0 + per) : uh;
    for (unsigned r = r0 + t; r < r1; r += TF_G_THREADS) out6[e * uh + r] = tf_g_vq_row(wd, uh, um, r, m);
}

extern "C" __global__ void __launch_bounds__(TF_G_THREADS) tf_ds41_expert_combine6(
    const float* out6, const float* coeff, float* combined, int H) {
    const unsigned t = blockIdx.x * blockDim.x + threadIdx.x;
    if (t >= unsigned(H)) return;
    float sum = out6[t] * coeff[0];
    for (unsigned i = 1; i < (unsigned)TF_G_EXPERTS; ++i) sum += out6[i * unsigned(H) + t] * coeff[i];
    combined[t] = sum;
}

// Split-K VQ projection: the reference kernel gives one thread a whole output row (serial over nc/8
// codebook entries), so a 2304-row projection only ever fills a couple of CUs. Here one warp owns a
// row: each lane takes every 32nd 8-wide block and the warp tree-reduces. Same arithmetic per element,
// different summation order (rounded to bf16 afterwards, so parity is preserved in practice).
extern "C" __global__ void __launch_bounds__(256) tf_ds41_vq_project_fast(
    const unsigned char* w, unsigned nr, unsigned nc, const float* x, float* y) {
    const unsigned warp = threadIdx.x >> 5u, lane = threadIdx.x & 31u;
    const unsigned r = blockIdx.x * 8u + warp;
    if (r >= nr) return;
    const unsigned nb = nc / 8u;
    const unsigned char* ix = w + 32784 + 2 * nr;
    const float g = tf_g_load_h(w + 32784 + 2 * r);
    float sum = 0.0f;
    for (unsigned j = lane; j < nb; j += 32u) {
        const unsigned b = (r * nb + j) * 11u, k = b / 8u;
        unsigned v = ix[k] | (unsigned(ix[k + 1]) << 8);
        if ((b & 7u) > 5u) v |= unsigned(ix[k + 2]) << 16;
        const unsigned woff = 16 + 16 * ((v >> (b & 7u)) & 2047u);
        for (unsigned i = 0; i < 8; ++i) sum += (tf_g_load_h(w + woff + 2 * i) * g) * x[8 * j + i];
    }
    for (unsigned o = 16; o > 0; o >>= 1) sum += __shfl_down(sum, o);
    if (lane == 0) y[r] = sum;
}

// Split-K engram gate: the reference gives one thread a whole 25600 x 6144 row (6144 serial steps,
// latency-bound on LUT loads). Four lanes share a row, each taking one residue class of the reference's
// (s0+s1)+(s2+s3) partial sums, so the result is bit-identical.
extern "C" __global__ void __launch_bounds__(256) tf_ds41_engram_project_fast(
    const unsigned char* w, const unsigned short* rows, const float* lut, float* dense, int I, int O) {
    __shared__ float red[256];
    const unsigned lane4 = threadIdx.x & 3u;
    const unsigned slot = threadIdx.x >> 2;
    const int n = int(blockIdx.x * 64u + slot);
    const bool live = n < O;
    float s = 0.0f;
    if (live) {
        const int b = n / 32;
        const unsigned char* src = w + (size_t)b * I * 32 + (size_t)(n % 32) * I;
        const unsigned char* sc = w + (size_t)I * O + (size_t)b * (I / 32);
        const unsigned short* row = rows;
        for (int j = int(lane4); j < I; j += 4) {
            const unsigned e = (unsigned)sc[j >> 5];
            const float mul = e == 0u || e == 255u ? 0.0f : __builtin_bit_cast(float, e << 23);
            s += __builtin_bit_cast(float, (unsigned)row[j] << 16) * mul * __ldg(lut + src[j]);
        }
    }
    red[threadIdx.x] = s;
    __syncthreads();
    if (live && lane4 == 0) {
        const unsigned base = slot * 4u;
        const float sum = (red[base + 0] + red[base + 1]) + (red[base + 2] + red[base + 3]);
        const unsigned bits = __builtin_bit_cast(unsigned, sum);
        dense[n] = __builtin_bit_cast(float, (bits + 32767u + ((bits >> 16) & 1u)) & 0xffff0000u);
    }
}
