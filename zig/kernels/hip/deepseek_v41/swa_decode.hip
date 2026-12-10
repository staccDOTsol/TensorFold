// Correctness-first HIP SWA decode for DeepSeek V4.1. Separate from the packed
// production KV path: Q and shared K=V are already RoPE'd FP32, the caller
// has committed the current row, and all inputs are finite. One 256-thread
// block per query head; integer position below INT_MAX; one sequence per launch.
#include <hip/hip_runtime.h>

extern "C" __global__ __launch_bounds__(256)
void tf_dsv41_swa_dense_f32(const float* q, const float* kv_ring,
                          const float* sink, const float* cos_sin,
                          int pos, float* out) {
    constexpr int W = 512, WIN = 128, RING = 256, NOPE = 448;
    const int head = blockIdx.x;
    const int lane = threadIdx.x;
    const int d = 2 * lane;
    const int row = head * W + d;
    const float q0 = q[row], q1 = q[row + 1];
    float y0 = 0, y1 = 0;
    __shared__ float partial[RING], max_s, mass, carry, weight;
    if (lane == 0) { max_s = sink[head]; mass = 1; }
    const int lo = pos >= WIN - 1 ? pos - (WIN - 1) : 0;
    const int count = pos - lo + 1;
    for (int i = 0; i < count; ++i) {
        const float* kv = kv_ring + ((lo + i) & (RING - 1)) * W + d;
        const float k0 = kv[0], k1 = kv[1];
        partial[lane] = q0 * k0 + q1 * k1;
        __syncthreads();
        for (int step = RING / 2; step > 0; step /= 2) {
            if (lane < step) partial[lane] += partial[lane + step];
            __syncthreads();
        }
        if (lane == 0) {
            const float score = partial[0] * 0.04419417382415922f;
            const float next = fmaxf(max_s, score);
            carry = expf(max_s - next);
            weight = expf(score - next);
            mass = mass * carry + weight;
            max_s = next;
        }
        __syncthreads();
        y0 = y0 * carry + weight * k0;
        y1 = y1 * carry + weight * k1;
    }
    y0 /= mass;
    y1 /= mass;
    if (d >= NOPE) {
        const int p = (d - NOPE) / 2;
        const float c = cos_sin[p], s = cos_sin[32 + p];
        const float z0 = y0 * c + y1 * s;
        y1 = y1 * c - y0 * s;
        y0 = z0;
    }
    out[row] = y0;
    out[row + 1] = y1;
}

