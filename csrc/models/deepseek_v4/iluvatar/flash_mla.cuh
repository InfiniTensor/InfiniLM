#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cstdint>

namespace {

template <typename T>
__device__ __forceinline__ float load_float(const T *ptr);

template <>
__device__ __forceinline__ float load_float<__half>(const __half *ptr) {
    return __half2float(*ptr);
}

template <>
__device__ __forceinline__ float load_float<__nv_bfloat16>(const __nv_bfloat16 *ptr) {
    return __bfloat162float(*ptr);
}

template <typename T>
__device__ __forceinline__ void load_float2(const T *ptr, float &v0, float &v1) {
    v0 = load_float(ptr);
    v1 = load_float(ptr + 1);
}

template <>
__device__ __forceinline__ void load_float2<__half>(const __half *ptr, float &v0, float &v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const float2 f2 = __half22float2(*reinterpret_cast<const __half2 *>(ptr));
        v0 = f2.x;
        v1 = f2.y;
    } else {
        v0 = __half2float(ptr[0]);
        v1 = __half2float(ptr[1]);
    }
}

template <>
__device__ __forceinline__ void load_float2<__nv_bfloat16>(const __nv_bfloat16 *ptr, float &v0, float &v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(ptr));
        v0 = f2.x;
        v1 = f2.y;
    } else {
        v0 = __bfloat162float(ptr[0]);
        v1 = __bfloat162float(ptr[1]);
    }
}

template <typename T>
__device__ __forceinline__ T store_float(float value);

template <>
__device__ __forceinline__ __half store_float<__half>(float value) {
    return __float2half(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 store_float<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

template <typename T>
__device__ __forceinline__ void store_float2(T *ptr, float v0, float v1) {
    ptr[0] = store_float<T>(v0);
    ptr[1] = store_float<T>(v1);
}

template <>
__device__ __forceinline__ void store_float2<__half>(__half *ptr, float v0, float v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<__half2 *>(ptr) = __floats2half2_rn(v0, v1);
    } else {
        ptr[0] = __float2half(v0);
        ptr[1] = __float2half(v1);
    }
}

template <>
__device__ __forceinline__ void store_float2<__nv_bfloat16>(__nv_bfloat16 *ptr, float v0, float v1) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 3u) == 0u) {
        *reinterpret_cast<__nv_bfloat162 *>(ptr) = __floats2bfloat162_rn(v0, v1);
    } else {
        ptr[0] = __float2bfloat16(v0);
        ptr[1] = __float2bfloat16(v1);
    }
}

template <typename T>
__device__ __forceinline__ void load_float8(const T *ptr, float dst[8]) {
    if ((reinterpret_cast<uintptr_t>(ptr) & 15u) == 0u) {
        const uint4 raw = *reinterpret_cast<const uint4 *>(ptr);
        const T *p = reinterpret_cast<const T *>(&raw);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            load_float2(p + 2 * i, dst[2 * i], dst[2 * i + 1]);
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            load_float2(ptr + 2 * i, dst[2 * i], dst[2 * i + 1]);
        }
    }
}

template <typename T>
__device__ __forceinline__ void store_float8(T *ptr, const float src[8]) {
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        store_float2(ptr + 2 * i, src[2 * i], src[2 * i + 1]);
    }
}

// 32-lane sub-warp butterfly sum (explicit width=32 for 64-lane BI-V150 safety).
__device__ __forceinline__ float subwarp32_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_xor_sync(0xffffffffu, value, offset, 32);
    }
    return value;
}

// High-throughput 8-subwarp (256-thread) vectorized FlashMLA kernel for BI-V150:
// - Compile-time Dim specialization keeps Q, K, and Acc 100% in VGPRs (zero local-memory spill)
//   and uses 128-bit uint4 loads (8 fp16/bf16 per transaction, e.g. 2 uint4 loads/row for Dim=512).
// - Zero __syncthreads() inside the KV loop; single 8-subwarp merge + sink fusion at the end.
constexpr int kMlaSubWarps = 8;
constexpr int kMlaThreads = kMlaSubWarps * 32; // 256 threads
constexpr int kMlaMaxVec = 32;                // supports dim up to 1024 (32 * 32)

template <typename T, bool InlineMeta, int Dim>
__global__ void flash_mla_subwarp_fixed_kernel(T *__restrict__ out,
                                               const T *__restrict__ query,
                                               const T *__restrict__ key,
                                               const float *__restrict__ sink,
                                               const int32_t *__restrict__ starts,
                                               const int32_t *__restrict__ lens,
                                               int4 inline_starts,
                                               int4 inline_lens,
                                               int heads,
                                               float scale) {
    static_assert(Dim % 256 == 0, "Dim must be a multiple of 256 (32 lanes * 8 elems)");
    constexpr int kChunks = Dim / 256; // number of uint4 (8-elem) chunks per lane
    const int head = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (head >= heads) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int start = 0;
    int len = 0;
    if constexpr (InlineMeta) {
        start = token == 0 ? inline_starts.x : (token == 1 ? inline_starts.y : (token == 2 ? inline_starts.z : inline_starts.w));
        len = token == 0 ? inline_lens.x : (token == 1 ? inline_lens.y : (token == 2 ? inline_lens.z : inline_lens.w));
    } else {
        start = starts[token];
        len = lens[token];
    }

    const T *q_row = query + (static_cast<long long>(token) * heads + head) * Dim;
    float q_reg[kChunks][8];
    float acc[kChunks][8];
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int d = (c * 32 + lane) * 8;
        load_float8(q_row + d, q_reg[c]);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            acc[c][i] = 0.0f;
        }
    }

    float local_m = -INFINITY;
    float local_l = 0.0f;
    const T *k_base = key + static_cast<long long>(start) * Dim;

    for (int s = warp; s < len; s += kMlaSubWarps) {
        const T *k_row = k_base + static_cast<long long>(s) * Dim;
        float k_reg[kChunks][8];
        float dot = 0.0f;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int d = (c * 32 + lane) * 8;
            load_float8(k_row + d, k_reg[c]);
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                dot = fmaf(q_reg[c][i], k_reg[c][i], dot);
            }
        }
        const float score = subwarp32_sum(dot) * scale;
        const float next_m = fmaxf(local_m, score);
        const float alpha = __expf(local_m - next_m);
        const float prob = __expf(score - next_m);
        local_l = local_l * alpha + prob;
        local_m = next_m;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                acc[c][i] = fmaf(prob, k_reg[c][i], acc[c][i] * alpha);
            }
        }
    }

    extern __shared__ float smem[];
    float *s_m = smem;
    float *s_l = s_m + kMlaSubWarps;
    float *s_acc = s_l + kMlaSubWarps;

    if (lane == 0) {
        s_m[warp] = local_m;
        s_l[warp] = local_l;
    }
    float *warp_acc = s_acc + warp * Dim;
#pragma unroll
    for (int c = 0; c < kChunks; ++c) {
        const int d = (c * 32 + lane) * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            warp_acc[d + i] = acc[c][i];
        }
    }
    __syncthreads();

    if (warp == 0) {
        float gm = sink[head];
#pragma unroll
        for (int w = 0; w < kMlaSubWarps; ++w) {
            gm = fmaxf(gm, s_m[w]);
        }
        float gl = __expf(sink[head] - gm);
        float coeffs[kMlaSubWarps];
#pragma unroll
        for (int w = 0; w < kMlaSubWarps; ++w) {
            const float wl = s_l[w];
            const float c = wl > 0.0f ? __expf(s_m[w] - gm) : 0.0f;
            coeffs[w] = c;
            gl += wl * c;
        }
        const float inv = gl > 0.0f ? (1.0f / gl) : 0.0f;
        T *o_row = out + (static_cast<long long>(token) * heads + head) * Dim;
#pragma unroll
        for (int c = 0; c < kChunks; ++c) {
            const int d = (c * 32 + lane) * 8;
            float out_v[8];
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float sum = 0.0f;
#pragma unroll
                for (int w = 0; w < kMlaSubWarps; ++w) {
                    const float cw = coeffs[w];
                    if (cw > 0.0f) {
                        sum = fmaf(s_acc[w * Dim + d + i], cw, sum);
                    }
                }
                out_v[i] = sum * inv;
            }
            store_float8(o_row + d, out_v);
        }
    }
}

template <typename T, bool InlineMeta>
__global__ void flash_mla_subwarp_kernel(T *__restrict__ out,
                                         const T *__restrict__ query,
                                         const T *__restrict__ key,
                                         const float *__restrict__ sink,
                                         const int32_t *__restrict__ starts,
                                         const int32_t *__restrict__ lens,
                                         int4 inline_starts,
                                         int4 inline_lens,
                                         int heads,
                                         int dim,
                                         float scale) {
    const int head = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    if (head >= heads) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int pairs = dim >> 6; // number of float2 pairs per lane (dim = 64 * pairs)

    int start = 0;
    int len = 0;
    if constexpr (InlineMeta) {
        start = token == 0 ? inline_starts.x : (token == 1 ? inline_starts.y : (token == 2 ? inline_starts.z : inline_starts.w));
        len = token == 0 ? inline_lens.x : (token == 1 ? inline_lens.y : (token == 2 ? inline_lens.z : inline_lens.w));
    } else {
        start = starts[token];
        len = lens[token];
    }

    const T *q_row = query + (static_cast<long long>(token) * heads + head) * dim;
    float q_reg[kMlaMaxVec];
    float acc[kMlaMaxVec];
    for (int p = 0; p < pairs; ++p) {
        const int d = (p * 32 + lane) * 2;
        load_float2(q_row + d, q_reg[2 * p], q_reg[2 * p + 1]);
        acc[2 * p] = 0.0f;
        acc[2 * p + 1] = 0.0f;
    }

    float local_m = -INFINITY;
    float local_l = 0.0f;
    const T *k_base = key + static_cast<long long>(start) * dim;

    for (int s = warp; s < len; s += kMlaSubWarps) {
        const T *k_row = k_base + static_cast<long long>(s) * dim;
        float k_reg[kMlaMaxVec];
        float dot = 0.0f;
        for (int p = 0; p < pairs; ++p) {
            const int d = (p * 32 + lane) * 2;
            float k0, k1;
            load_float2(k_row + d, k0, k1);
            k_reg[2 * p] = k0;
            k_reg[2 * p + 1] = k1;
            dot += q_reg[2 * p] * k0 + q_reg[2 * p + 1] * k1;
        }
        const float score = subwarp32_sum(dot) * scale;
        const float next_m = fmaxf(local_m, score);
        const float alpha = __expf(local_m - next_m);
        const float prob = __expf(score - next_m);
        local_l = local_l * alpha + prob;
        local_m = next_m;
        for (int p = 0; p < pairs; ++p) {
            acc[2 * p] = acc[2 * p] * alpha + prob * k_reg[2 * p];
            acc[2 * p + 1] = acc[2 * p + 1] * alpha + prob * k_reg[2 * p + 1];
        }
    }

    // Merge the 8 sub-warps in shared memory once.
    extern __shared__ float smem[];
    float *s_m = smem;                                 // [kMlaSubWarps]
    float *s_l = s_m + kMlaSubWarps;                   // [kMlaSubWarps]
    float *s_acc = s_l + kMlaSubWarps;                 // [kMlaSubWarps * dim]

    if (lane == 0) {
        s_m[warp] = local_m;
        s_l[warp] = local_l;
    }
    float *warp_acc = s_acc + warp * dim;
    for (int p = 0; p < pairs; ++p) {
        const int d = (p * 32 + lane) * 2;
        warp_acc[d] = acc[2 * p];
        warp_acc[d + 1] = acc[2 * p + 1];
    }
    __syncthreads();

    if (warp == 0) {
        float gm = sink[head];
#pragma unroll
        for (int w = 0; w < kMlaSubWarps; ++w) {
            gm = fmaxf(gm, s_m[w]);
        }
        float gl = __expf(sink[head] - gm);
        float coeffs[kMlaSubWarps];
#pragma unroll
        for (int w = 0; w < kMlaSubWarps; ++w) {
            const float wl = s_l[w];
            const float c = wl > 0.0f ? __expf(s_m[w] - gm) : 0.0f;
            coeffs[w] = c;
            gl += wl * c;
        }
        const float inv = gl > 0.0f ? (1.0f / gl) : 0.0f;
        T *o_row = out + (static_cast<long long>(token) * heads + head) * dim;
        for (int p = 0; p < pairs; ++p) {
            const int d = (p * 32 + lane) * 2;
            float v0 = 0.0f;
            float v1 = 0.0f;
#pragma unroll
            for (int w = 0; w < kMlaSubWarps; ++w) {
                const float c = coeffs[w];
                if (c > 0.0f) {
                    v0 += s_acc[w * dim + d] * c;
                    v1 += s_acc[w * dim + d + 1] * c;
                }
            }
            store_float2(o_row + d, v0 * inv, v1 * inv);
        }
    }
}

__device__ __forceinline__ float block_sum(float value, float *scratch) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    value = subwarp32_sum(value);
    if (lane == 0) {
        scratch[warp] = value;
    }
    __syncthreads();
    const int warps = blockDim.x >> 5;
    value = threadIdx.x < warps ? scratch[threadIdx.x] : 0.0f;
    if (warp == 0) {
        value = subwarp32_sum(value);
        if (lane == 0) {
            scratch[0] = value;
        }
    }
    __syncthreads();
    return scratch[0];
}

// Generic fallback for arbitrary head dimensions.
template <typename T>
__global__ void flash_mla_generic_kernel(T *__restrict__ out,
                                         const T *__restrict__ query,
                                         const T *__restrict__ key,
                                         const float *__restrict__ sink,
                                         const int32_t *__restrict__ starts,
                                         const int32_t *__restrict__ lens,
                                         int heads,
                                         int dim,
                                         float scale) {
    constexpr int kMaxVec = 8;
    const int head = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int tid = static_cast<int>(threadIdx.x);
    if (head >= heads) {
        return;
    }
    const int vec = (dim + static_cast<int>(blockDim.x) - 1) / static_cast<int>(blockDim.x);
    extern __shared__ float shared[];
    float *q = shared;
    float *scratch = shared + dim;

    const T *q_row = query + (static_cast<long long>(token) * heads + head) * dim;
    for (int d = tid; d < dim; d += static_cast<int>(blockDim.x)) {
        q[d] = load_float(q_row + d);
    }
    __syncthreads();

    const int start = starts[token];
    const int len = lens[token];
    const T *k_base = key + static_cast<long long>(start) * dim;
    float acc[kMaxVec];
    for (int i = 0; i < vec; ++i) {
        acc[i] = 0.0f;
    }
    float row_max = -INFINITY;
    float row_sum = 0.0f;

    for (int s = 0; s < len; ++s) {
        const T *k_row = k_base + static_cast<long long>(s) * dim;
        float k_reg[kMaxVec];
        float partial = 0.0f;
        for (int i = 0; i < vec; ++i) {
            const int d = tid + i * static_cast<int>(blockDim.x);
            if (d < dim) {
                const float kv = load_float(k_row + d);
                k_reg[i] = kv;
                partial += q[d] * kv;
            }
        }
        partial = block_sum(partial, scratch) * scale;
        const float next_max = fmaxf(row_max, partial);
        const float alpha = __expf(row_max - next_max);
        const float prob = __expf(partial - next_max);
        row_sum = row_sum * alpha + prob;
        row_max = next_max;
        for (int i = 0; i < vec; ++i) {
            const int d = tid + i * static_cast<int>(blockDim.x);
            if (d < dim) {
                acc[i] = acc[i] * alpha + prob * k_reg[i];
            }
        }
    }

    const float sink_logit = sink[head];
    const float next_max = fmaxf(row_max, sink_logit);
    const float alpha = __expf(row_max - next_max);
    row_sum = row_sum * alpha + __expf(sink_logit - next_max);
    T *o_row = out + (static_cast<long long>(token) * heads + head) * dim;
    const float inv = row_sum == 0.0f ? 0.0f : 1.0f / row_sum;
    for (int i = 0; i < vec; ++i) {
        const int d = tid + i * static_cast<int>(blockDim.x);
        if (d < dim) {
            o_row[d] = store_float<T>(acc[i] * alpha * inv);
        }
    }
}
} // namespace
