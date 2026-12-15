// Fused device-side kernels for DeepSeek-V4-Flash.
//
// Two stages that used to be chains of small framework ops (and, for mHC, host
// math between full device drains) run here as single launches:
//
//  * mhc_pre: rms scaling, the sigmoid pre/post mixes and the sinkhorn
//    combination, straight off the [tokens, mix] GEMM output. mhc_pre runs
//    twice per decoder layer and the host version drained the device twice per
//    call, so this was the largest host stall in decode.
//  * rope: one launch per call instead of the cast/narrow/mul/cat chain that
//    apply_rope used to build, three or four times per layer.
//
// Built into libdsv4_kernels.so, which InfiniLM loads lazily from its own
// directory; when the library is missing the model falls back to the host
// implementations in deepseek_v4_runtime.cpp.

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

namespace {

// hc_mult is 4 for the released checkpoints; keep some headroom so a larger
// value still works instead of silently falling back to the host path.
constexpr int kMaxHc = 16;

__device__ __forceinline__ float sigmoid_f(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// Byte-for-byte the same sequence as sinkhorn_cpu() in deepseek_v4_runtime.cpp:
// row softmax with max subtraction, add eps, column normalise, then alternate
// row/column normalisation for the remaining iterations.
__device__ void sinkhorn_f(float *m, int hc, int iters, float eps) {
    for (int row = 0; row < hc; ++row) {
        float *r = m + row * hc;
        float max_v = r[0];
        for (int c = 1; c < hc; ++c) {
            max_v = fmaxf(max_v, r[c]);
        }
        float denom = 0.0f;
        for (int c = 0; c < hc; ++c) {
            r[c] = expf(r[c] - max_v);
            denom += r[c];
        }
        for (int c = 0; c < hc; ++c) {
            r[c] = r[c] / denom + eps;
        }
    }
    for (int c = 0; c < hc; ++c) {
        float denom = 0.0f;
        for (int row = 0; row < hc; ++row) {
            denom += m[row * hc + c];
        }
        denom += eps;
        for (int row = 0; row < hc; ++row) {
            m[row * hc + c] /= denom;
        }
    }
    for (int iter = 1; iter < iters; ++iter) {
        for (int row = 0; row < hc; ++row) {
            float *r = m + row * hc;
            float denom = eps;
            for (int c = 0; c < hc; ++c) {
                denom += r[c];
            }
            for (int c = 0; c < hc; ++c) {
                r[c] /= denom;
            }
        }
        for (int c = 0; c < hc; ++c) {
            float denom = 0.0f;
            for (int row = 0; row < hc; ++row) {
                denom += m[row * hc + c];
            }
            denom += eps;
            for (int row = 0; row < hc; ++row) {
                m[row * hc + c] /= denom;
            }
        }
    }
}

// Fast register-resident Sinkhorn for the common hc == 4 case (16 floats).
// Uses reciprocal multiply (1/denom) instead of 4 divisions per row/col, keeping
// all 20 iterations in registers with zero shared-memory traffic.
__device__ __forceinline__ void sinkhorn_4x4_reg(float m[16], int iters, float eps) {
#pragma unroll
    for (int row = 0; row < 4; ++row) {
        const int r = row * 4;
        float max_v = fmaxf(fmaxf(m[r + 0], m[r + 1]), fmaxf(m[r + 2], m[r + 3]));
        float e0 = expf(m[r + 0] - max_v);
        float e1 = expf(m[r + 1] - max_v);
        float e2 = expf(m[r + 2] - max_v);
        float e3 = expf(m[r + 3] - max_v);
        float inv = 1.0f / (e0 + e1 + e2 + e3);
        m[r + 0] = e0 * inv + eps;
        m[r + 1] = e1 * inv + eps;
        m[r + 2] = e2 * inv + eps;
        m[r + 3] = e3 * inv + eps;
    }
#pragma unroll
    for (int c = 0; c < 4; ++c) {
        float inv = 1.0f / (m[0 + c] + m[4 + c] + m[8 + c] + m[12 + c] + eps);
        m[0 + c] *= inv;
        m[4 + c] *= inv;
        m[8 + c] *= inv;
        m[12 + c] *= inv;
    }
    for (int iter = 1; iter < iters; ++iter) {
#pragma unroll
        for (int row = 0; row < 4; ++row) {
            const int r = row * 4;
            float inv = 1.0f / (m[r + 0] + m[r + 1] + m[r + 2] + m[r + 3] + eps);
            m[r + 0] *= inv;
            m[r + 1] *= inv;
            m[r + 2] *= inv;
            m[r + 3] *= inv;
        }
#pragma unroll
        for (int c = 0; c < 4; ++c) {
            float inv = 1.0f / (m[0 + c] + m[4 + c] + m[8 + c] + m[12 + c] + eps);
            m[0 + c] *= inv;
            m[4 + c] *= inv;
            m[8 + c] *= inv;
            m[12 + c] *= inv;
        }
    }
}

__global__ void mhc_pre_kernel(const float *__restrict__ gemm,
                               const float *__restrict__ sumsq,
                               const float *__restrict__ scale,
                               const float *__restrict__ base,
                               float *__restrict__ pre,
                               float *__restrict__ post,
                               float *__restrict__ comb,
                               int tokens,
                               int hc,
                               int mix,
                               float inv_count,
                               float rms_eps,
                               float hc_eps,
                               int iters,
                               float post_alpha) {
    const int t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    const float rms = rsqrtf(sumsq[t] * inv_count + rms_eps);
    const float *row = gemm + static_cast<long long>(t) * mix;
    float *pre_row = pre + static_cast<long long>(t) * hc;
    float *post_row = post + static_cast<long long>(t) * hc;

    if (hc == 4) {
        if (threadIdx.x == 0) {
            const float s0 = scale[0] * rms;
            const float s1 = scale[1] * rms;
            const float s2 = scale[2] * rms;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                pre_row[c] = sigmoid_f(s0 * row[c] + base[c]) + hc_eps;
                post_row[c] = sigmoid_f(s1 * row[4 + c] + base[4 + c]) * post_alpha;
            }
            float m[16];
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                m[i] = s2 * row[8 + i] + base[8 + i];
            }
            sinkhorn_4x4_reg(m, iters, hc_eps);
            float *dst = comb + static_cast<long long>(t) * 16;
#pragma unroll
            for (int i = 0; i < 16; ++i) {
                dst[i] = m[i];
            }
        }
        return;
    }

    __shared__ float sh_scale[3];
    __shared__ float sh_comb[kMaxHc * kMaxHc];
    if (threadIdx.x < 3) {
        sh_scale[threadIdx.x] = scale[threadIdx.x];
    }
    __syncthreads();
    for (int c = threadIdx.x; c < hc; c += blockDim.x) {
        pre_row[c] = sigmoid_f(sh_scale[0] * row[c] * rms + base[c]) + hc_eps;
        post_row[c] = sigmoid_f(sh_scale[1] * row[hc + c] * rms + base[hc + c]) * post_alpha;
    }
    if (threadIdx.x == 0) {
        for (int i = 0; i < hc * hc; ++i) {
            sh_comb[i] = sh_scale[2] * row[2 * hc + i] * rms + base[2 * hc + i];
        }
        sinkhorn_f(sh_comb, hc, iters, hc_eps);
        float *dst = comb + static_cast<long long>(t) * hc * hc;
        for (int i = 0; i < hc * hc; ++i) {
            dst[i] = sh_comb[i];
        }
    }
}

template <typename T>
__device__ __forceinline__ float to_f32(T v);
template <>
__device__ __forceinline__ float to_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ float to_f32<__nv_bfloat16>(__nv_bfloat16 v) { return __bfloat162float(v); }

template <typename T>
__device__ __forceinline__ T from_f32(float v);
template <>
__device__ __forceinline__ float from_f32<float>(float v) { return v; }
template <>
__device__ __forceinline__ __nv_bfloat16 from_f32<__nv_bfloat16>(float v) { return __float2bfloat16(v); }
template <>
__device__ __forceinline__ __half from_f32<__half>(float v) { return __float2half(v); }

// The paired (interleaved) half-rotation used by the model: the last `rope`
// lanes of each row are rotated in place, the leading `nope` lanes are copied
// by the caller. `pos` holds one position per token, shared by all `heads` rows
// of that token.
template <typename T>
__global__ void rope_kernel(T *__restrict__ x,
                            const float *__restrict__ cos_sin,
                            const long long *__restrict__ pos,
                            long long rows,
                            int heads,
                            int dim,
                            int nope,
                            int rope,
                            int inverse) {
    // The elementwise path this replaces evaluates every multiply and every add
    // as its own kernel, so each step rounds on its own. Contracting them into an
    // FMA changes the last bit of a handful of lanes per call, and on the bf16
    // ties that happen about twice per call that is enough to flip a greedy
    // token, so scripts/build_kernels.sh passes -ffp-contract=off. The rounded
    // intrinsics do not help here: clang defines __fadd_rn/__fmul_rn as plain
    // `+`/`*`, and this pragma is not honoured in device code by this toolchain.
#pragma clang fp contract(off)
    const int half = rope >> 1;
    const long long total = rows * half;
    for (long long idx = static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x;
         idx < total;
         idx += static_cast<long long>(gridDim.x) * blockDim.x) {
        const long long row = idx / half;
        const int i = static_cast<int>(idx - row * half);
        const float *cs = cos_sin + pos[row / heads] * rope;
        const float c = cs[i];
        const float s = cs[i + half];
        T *lane = x + row * dim + nope + 2 * i;
        const float x0 = to_f32<T>(lane[0]);
        const float x1 = to_f32<T>(lane[1]);
        float y0;
        float y1;
        if (!inverse) {
            y0 = x0 * c - x1 * s;
            y1 = x0 * s + x1 * c;
        } else {
            y0 = x0 * c + x1 * s;
            y1 = x1 * c - x0 * s;
        }
        lane[0] = from_f32<T>(y0);
        lane[1] = from_f32<T>(y1);
    }
}

// --- MoE routing -------------------------------------------------------------
// The router used to be the model's worst host stall: download [tokens, 256]
// logits, softplus/sqrt + bias + top-k on the CPU, rebuild the route table,
// upload it. Measured on this box that is ~1.25 ms of wall per decoder layer,
// 40% of decode time, because the eight TP ranks have to line up again at the
// next collective after it. The selection below is the host code transcribed,
// so the layer never round-trips.

// Same expression the host uses: softplus, clamped at +-20, then sqrt.
__device__ __forceinline__ float softplus_sqrt(float v) {
    const float sp = v > 20.0f ? v : (v < -20.0f ? expf(v) : log1pf(expf(v)));
    return sqrtf(fmaxf(sp, 0.0f));
}

// Far more experts per token than the released checkpoints use (topk is 6-8);
// only the block's index arithmetic depends on it, and it is checked on entry.
constexpr int kRouterMaxTopK = 16;
constexpr int kRouterThreads = 256;

// One block per token. The k-th chosen expert is the argmax of the biased
// score, with the lower expert index winning a tie - families of checkpoints
// have exact ties in the bias vector and the host's partial_sort then keeps the
// lower index too.
__global__ void router_topk_kernel(const float *__restrict__ logits,
                                   const float *__restrict__ bias,
                                   const long long *__restrict__ tid2eid,
                                   const long long *__restrict__ token_ids,
                                   int tokens,
                                   int n_experts,
                                   int topk,
                                   int hash_mode,
                                   int tp_size,
                                   int tp_rank,
                                   int *__restrict__ chosen_id,
                                   float *__restrict__ chosen_w,
                                   int *__restrict__ counts) {
    extern __shared__ float sh_scores[];
    float *raw = sh_scores + n_experts;
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) {
        return;
    }
    const float *row = logits + static_cast<long long>(t) * n_experts;
    for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += static_cast<int>(blockDim.x)) {
        const float r = softplus_sqrt(row[e]);
        raw[e] = r;
        sh_scores[e] = r + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncthreads();

    if (hash_mode) {
        // Hash routing takes the expert set from the token id and the weights
        // from the same scores, so there is nothing to rank.
        if (static_cast<int>(threadIdx.x) < topk) {
            const long long tid = token_ids[t];
            const int id = static_cast<int>(tid2eid[tid * topk + threadIdx.x]);
            chosen_id[t * topk + threadIdx.x] = id;
            chosen_w[t * topk + threadIdx.x] = raw[id];
        }
        __syncthreads();
        if (threadIdx.x == 0) {
            for (int k = 0; k < topk; ++k) {
                const int id = chosen_id[t * topk + k];
                if (id % tp_size == tp_rank) {
                    atomicAdd(counts + id / tp_size, 1);
                }
            }
        }
        return;
    }

    __shared__ float red_val[kRouterThreads];
    __shared__ int red_idx[kRouterThreads];
    for (int k = 0; k < topk; ++k) {
        float best = -CUDART_INF_F;
        int best_i = n_experts;
        for (int e = static_cast<int>(threadIdx.x); e < n_experts; e += static_cast<int>(blockDim.x)) {
            if (sh_scores[e] > best) {
                best = sh_scores[e];
                best_i = e;
            }
        }
        red_val[threadIdx.x] = best;
        red_idx[threadIdx.x] = best_i;
        __syncthreads();
        for (int stride = kRouterThreads / 2; stride > 0; stride >>= 1) {
            if (static_cast<int>(threadIdx.x) < stride) {
                const float other = red_val[threadIdx.x + stride];
                const int other_i = red_idx[threadIdx.x + stride];
                if (other > red_val[threadIdx.x]
                    || (other == red_val[threadIdx.x] && other_i < red_idx[threadIdx.x])) {
                    red_val[threadIdx.x] = other;
                    red_idx[threadIdx.x] = other_i;
                }
            }
            __syncthreads();
        }
        if (threadIdx.x == 0) {
            const int id = red_idx[0];
            chosen_id[t * topk + k] = id;
            chosen_w[t * topk + k] = raw[id];
            sh_scores[id] = -CUDART_INF_F;
            if (id < n_experts && id % tp_size == tp_rank) {
                atomicAdd(counts + id / tp_size, 1);
            }
        }
        __syncthreads();
    }
}

// Turns the per-token choices into the layout the expert GEMM expects: rows
// grouped by local expert, and within an expert in (token, k) order, which is
// exactly what the host's stable_sort over its push order produced. Single
// thread: at most tokens*topk <= 96 routes and <= 32 local experts.
__global__ void router_emit_kernel(const int *__restrict__ chosen_id,
                                   const float *__restrict__ chosen_w,
                                   int tokens,
                                   int topk,
                                   int tp_size,
                                   int tp_rank,
                                   int renormalize,
                                   float routed_scale,
                                   int local_experts,
                                   int rows_cap,
                                   int *__restrict__ counts,
                                   int *__restrict__ row_token,
                                   float *__restrict__ row_weight,
                                   float *__restrict__ mix) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    // Exclusive prefix sum of the counts; each expert's cursor advances as its
    // routes are placed, which is what makes the order stable.
    int cursor[64];
    int off = 0;
    for (int e = 0; e < local_experts; ++e) {
        cursor[e] = off;
        off += counts[e];
    }
    const int total = off;
    for (int t = 0; t < tokens; ++t) {
        float denom = 0.0f;
        for (int k = 0; k < topk; ++k) {
            denom += chosen_w[t * topk + k];
        }
        for (int k = 0; k < topk; ++k) {
            const int e = chosen_id[t * topk + k];
            if (e % tp_size != tp_rank) {
                continue;
            }
            float w = chosen_w[t * topk + k];
            if (renormalize && denom != 0.0f) {
                w /= denom;
            }
            w *= routed_scale;
            const int slot = cursor[e / tp_size]++;
            row_token[slot] = t;
            row_weight[slot] = w;
            mix[t * rows_cap + slot] = w;
        }
    }
    // Rows past the live route count are never written by the GEMM; the gather
    // still reads their index, so point them at token 0 and zero their weight.
    for (int r = total; r < rows_cap; ++r) {
        row_token[r] = 0;
        row_weight[r] = 0.0f;
    }
}

// --- expert GEMM with device-side token counts -------------------------------
// Uses SWAR 4-nibble sign extension + hardware __dp4a + 128-bit uint4 weight loads
// and caches active expert offsets in shared memory once per block.
constexpr int kGroupWarps = 8;
constexpr int kGroupRowsPerPass = 8;

__device__ __forceinline__ int group_unpack_lo_s8x4(uint32_t w) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    return static_cast<int>(lo | ((lo & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ int group_unpack_hi_s8x4(uint32_t w) {
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    return static_cast<int>(hi | ((hi & 0x08080808u) * 0x1Eu));
}

template <typename T, int MRows>
__device__ __forceinline__ void group_dp4a_fixed(T *__restrict__ out,
                                                 const int8_t *__restrict__ input,
                                                 const uint32_t *__restrict__ packed,
                                                 const float *__restrict__ input_scale,
                                                 float w_scale,
                                                 int row0,
                                                 int col,
                                                 int n,
                                                 int k,
                                                 int words,
                                                 int lane) {
    int acc[MRows];
#pragma unroll
    for (int m = 0; m < MRows; ++m) {
        acc[m] = 0;
    }
    for (int wi = lane * 4; wi < words; wi += 128) {
        const uint4 w4 = *reinterpret_cast<const uint4 *>(packed + wi);
        const int wlo0 = group_unpack_lo_s8x4(w4.x);
        const int whi0 = group_unpack_hi_s8x4(w4.x);
        const int wlo1 = group_unpack_lo_s8x4(w4.y);
        const int whi1 = group_unpack_hi_s8x4(w4.y);
        const int wlo2 = group_unpack_lo_s8x4(w4.z);
        const int whi2 = group_unpack_hi_s8x4(w4.z);
        const int wlo3 = group_unpack_lo_s8x4(w4.w);
        const int whi3 = group_unpack_hi_s8x4(w4.w);
        const int base_k = wi * 8;
#pragma unroll
        for (int m = 0; m < MRows; ++m) {
            const int8_t *arow = input + static_cast<long long>(row0 + m) * k + base_k;
            const uint4 alo = *reinterpret_cast<const uint4 *>(arow);
            const uint4 ahi = *reinterpret_cast<const uint4 *>(arow + 16);
            int sum = acc[m];
            sum = __dp4a(wlo0, static_cast<int>(alo.x), sum);
            sum = __dp4a(whi0, static_cast<int>(ahi.x), sum);
            sum = __dp4a(wlo1, static_cast<int>(alo.y), sum);
            sum = __dp4a(whi1, static_cast<int>(ahi.y), sum);
            sum = __dp4a(wlo2, static_cast<int>(alo.z), sum);
            sum = __dp4a(whi2, static_cast<int>(ahi.z), sum);
            sum = __dp4a(wlo3, static_cast<int>(alo.w), sum);
            sum = __dp4a(whi3, static_cast<int>(ahi.w), sum);
            acc[m] = sum;
        }
    }
#pragma unroll
    for (int m = 0; m < MRows; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc[m] += __shfl_down_sync(0xFFFFFFFFu, acc[m], off, 32);
        }
        if (lane == 0) {
            const float scale = 18.0f * input_scale[row0 + m] * w_scale;
            out[static_cast<long long>(row0 + m) * n + col] =
                from_f32<T>(static_cast<float>(acc[m]) * scale);
        }
    }
}

template <typename T>
__global__ void group_gemm_kernel(T *__restrict__ out,
                                  const int8_t *__restrict__ input,
                                  const int8_t *__restrict__ weight,
                                  const float *__restrict__ input_scale,
                                  const float *__restrict__ weight_scale,
                                  const int *__restrict__ counts,
                                  int experts,
                                  int n,
                                  int k,
                                  int k_packed) {
    __shared__ int sh_active_expert[64];
    __shared__ int sh_active_row0[64];
    __shared__ int sh_active_rows[64];
    __shared__ int sh_num_active;
    if (threadIdx.x == 0) {
        int row_off = 0;
        int na = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = counts[e];
            if (c > 0) {
                sh_active_expert[na] = e;
                sh_active_row0[na] = row_off;
                sh_active_rows[na] = c;
                ++na;
                row_off += c;
            }
        }
        sh_num_active = na;
    }
    __syncthreads();

    const int num_active = sh_num_active;
    if (num_active == 0) {
        return;
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col = static_cast<int>(blockIdx.x) * kGroupWarps + warp;
    if (col >= n) {
        return;
    }
    const int words = k_packed / 4;

    for (int idx = 0; idx < num_active; ++idx) {
        const int expert = sh_active_expert[idx];
        const int row0 = sh_active_row0[idx];
        const int rows = sh_active_rows[idx];

        const int8_t *expert_weight = weight + static_cast<long long>(expert) * n * k_packed;
        const uint32_t *packed = reinterpret_cast<const uint32_t *>(
            expert_weight + static_cast<long long>(col) * k_packed);
        const float w_scale = weight_scale[static_cast<long long>(expert) * n + col];

        for (int m0 = 0; m0 < rows; m0 += kGroupRowsPerPass) {
            const int mrows = min(kGroupRowsPerPass, rows - m0);
            const int base_row = row0 + m0;
            switch (mrows) {
            case 1:
                group_dp4a_fixed<T, 1>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            case 2:
                group_dp4a_fixed<T, 2>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            case 3:
                group_dp4a_fixed<T, 3>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            case 4:
                group_dp4a_fixed<T, 4>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            case 5:
                group_dp4a_fixed<T, 5>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            case 6:
                group_dp4a_fixed<T, 6>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            case 7:
                group_dp4a_fixed<T, 7>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            default:
                group_dp4a_fixed<T, kGroupRowsPerPass>(out, input, packed, input_scale, w_scale, base_row, col, n, k, words, lane);
                break;
            }
        }
    }
}

// One block per compressed row: the online softmax over the n_ctx state rows,
// the RMS scale and the partial RoPE. This is the loop in
// DeepseekV4Attention::forward that used to drain the whole slab of state rows
// to the host first.
constexpr int kEmitThreads = 256;

__device__ __forceinline__ void compress_emit_row(const float *__restrict__ state,
                                                 int pos,
                                                 int slab_lo,
                                                 int ratio,
                                                 int n_ctx,
                                                 int head,
                                                 int width,
                                                 int nope,
                                                 int rope_dim,
                                                 const float *__restrict__ norm_weight,
                                                 const float *__restrict__ inv_freq,
                                                 float eps,
                                                 float *__restrict__ row,
                                                 float *__restrict__ sh) {
    const int stride = width * 2;
    const int start = pos - n_ctx + 1;
    for (int d = threadIdx.x; d < head; d += kEmitThreads) {
        float running_max = -CUDART_INF_F;
        float running_sum = 0.0f;
        float acc = 0.0f;
        for (int step = 0; step < n_ctx; ++step) {
            const int pos_t = start + step;
            if (pos_t < 0) {
                continue;
            }
            const int head_off = step >= ratio ? head : 0;
            // `state` already points at the slab's first row.
            const float *base = state + static_cast<long long>(pos_t - slab_lo) * stride;
            const float kv_part = base[head_off + d];
            const float score_part = base[width + head_off + d];
            const float new_max = fmaxf(running_max, score_part);
            const float old_scale = expf(running_max - new_max);
            const float score_scale = expf(score_part - new_max);
            acc = acc * old_scale + kv_part * score_scale;
            running_sum = running_sum * old_scale + score_scale;
            running_max = new_max;
        }
        sh[d] = running_sum == 0.0f ? 0.0f : acc / running_sum;
    }
    __syncthreads();
    float variance = 0.0f;
    for (int d = threadIdx.x; d < head; d += kEmitThreads) {
        variance += sh[d] * sh[d];
    }
    __shared__ float red[kEmitThreads];
    red[threadIdx.x] = variance;
    __syncthreads();
    for (int off = kEmitThreads / 2; off > 0; off >>= 1) {
        if (threadIdx.x < off) {
            red[threadIdx.x] += red[threadIdx.x + off];
        }
        __syncthreads();
    }
    const float rrms = 1.0f / sqrtf(red[0] / static_cast<float>(head) + eps);
    for (int d = threadIdx.x; d < head; d += kEmitThreads) {
        sh[d] *= rrms * norm_weight[d];
    }
    __syncthreads();
    const int compressed_pos = (pos / ratio) * ratio;
    const int half = rope_dim / 2;
    for (int d = threadIdx.x; d < nope; d += kEmitThreads) {
        row[d] = sh[d];
    }
    for (int pair = threadIdx.x; pair < half; pair += kEmitThreads) {
        const float ang = static_cast<float>(compressed_pos) * inv_freq[pair];
        const float cos_v = cosf(ang);
        const float sin_v = sinf(ang);
        const int even = nope + pair * 2;
        const float x0 = sh[even];
        const float x1 = sh[even + 1];
        row[even] = x0 * cos_v - x1 * sin_v;
        row[even + 1] = x0 * sin_v + x1 * cos_v;
    }
}

__global__ void compress_emit_kernel(const float *__restrict__ state,
                                     const int *__restrict__ emit_pos,
                                     int n_emit,
                                     int slab_lo,
                                     int ratio,
                                     int n_ctx,
                                     int head,
                                     int width,
                                     int nope,
                                     int rope_dim,
                                     const float *__restrict__ norm_weight,
                                     const float *__restrict__ inv_freq,
                                     float eps,
                                     float *__restrict__ out) {
    extern __shared__ float sh[];
    const int e = blockIdx.x;
    if (e >= n_emit) {
        return;
    }
    compress_emit_row(state,
                      emit_pos[e],
                      slab_lo,
                      ratio,
                      n_ctx,
                      head,
                      width,
                      nope,
                      rope_dim,
                      norm_weight,
                      inv_freq,
                      eps,
                      out + static_cast<long long>(e) * head,
                      sh);
}

// The last thing a forward does: mix the hc streams with the sigmoid weights
// the head GEMM produced. The host version drained mixes+sumsq, applied the
// sigmoid there and uploaded the weights again; here the only host work left is
// the (already device-side) GEMM that produces `mixes`.
constexpr int kHcHeadThreads = 256;

__global__ void hc_head_kernel(const float *__restrict__ mixes,
                               const float *__restrict__ sumsq,
                               const float *__restrict__ scale,
                               const float *__restrict__ base,
                               const float *__restrict__ residual,
                               float *__restrict__ out,
                               int tokens,
                               int hc,
                               int hidden,
                               float denom_count,
                               float rms_eps,
                               float hc_eps) {
    const int t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    const float scale0 = scale != nullptr ? scale[0] : 1.0f;
    const float rms = 1.0f / sqrtf(sumsq[t] / denom_count + rms_eps);
    float pre[kMaxHc];
    for (int c = 0; c < hc; ++c) {
        pre[c] = sigmoid_f(scale0 * mixes[t * hc + c] * rms + base[c]) + hc_eps;
    }
    const float *res = residual + static_cast<long long>(t) * hc * hidden;
    float *row = out + static_cast<long long>(t) * hidden;
    for (int d = threadIdx.x; d < hidden; d += blockDim.x) {
        float acc = 0.0f;
        for (int c = 0; c < hc; ++c) {
            acc += pre[c] * res[static_cast<long long>(c) * hidden + d];
        }
        row[d] = acc;
    }
}

} // namespace

// Returns 0 on success and -1 for shapes this kernel does not handle, so the
// caller can fall back to the host implementation.
extern "C" int dsv4_mhc_pre_f32(const void *gemm,
                                const void *sumsq,
                                const void *scale,
                                const void *base,
                                void *pre,
                                void *post,
                                void *comb,
                                int tokens,
                                int hc,
                                int mix,
                                float inv_count,
                                float rms_eps,
                                float hc_eps,
                                int iters,
                                float post_alpha,
                                void *stream) {
    if (tokens <= 0 || hc <= 0 || hc > kMaxHc || mix != hc * (2 + hc)) {
        return -1;
    }
    mhc_pre_kernel<<<tokens, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(gemm),
        static_cast<const float *>(sumsq),
        static_cast<const float *>(scale),
        static_cast<const float *>(base),
        static_cast<float *>(pre),
        static_cast<float *>(post),
        static_cast<float *>(comb),
        tokens,
        hc,
        mix,
        inv_count,
        rms_eps,
        hc_eps,
        iters,
        post_alpha);
    return 0;
}

// elem_width is sizeof(T): 4 for f32, 2 for bf16. Returns -1 for shapes this
// kernel does not handle.
extern "C" int dsv4_rope_(void *x,
                          const void *cos_sin,
                          const void *pos,
                          long long rows,
                          int heads,
                          int dim,
                          int nope,
                          int rope,
                          int inverse,
                          int elem_width,
                          void *stream) {
    if (rows <= 0 || heads <= 0 || rope <= 0 || (rope & 1) != 0 || nope + rope != dim) {
        return -1;
    }
    const long long total = rows * (rope / 2);
    const int threads = 256;
    long long blocks = (total + threads - 1) / threads;
    if (blocks > 65535) {
        blocks = 65535;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (elem_width == 4) {
        rope_kernel<<<static_cast<int>(blocks), threads, 0, s>>>(
            static_cast<float *>(x), static_cast<const float *>(cos_sin),
            static_cast<const long long *>(pos), rows, heads, dim, nope, rope, inverse);
    } else if (elem_width == 2) {
        rope_kernel<<<static_cast<int>(blocks), threads, 0, s>>>(
            reinterpret_cast<__nv_bfloat16 *>(x), static_cast<const float *>(cos_sin),
            static_cast<const long long *>(pos), rows, heads, dim, nope, rope, inverse);
    } else {
        return -1;
    }
    return 0;
}

// Runs both router passes. `counts` must be zero-filled on the device and has
// one entry per local expert; `chosen_id`/`chosen_w` are scratch of size
// tokens*topk. Returns -1 for shapes this pair of kernels does not handle.
extern "C" int dsv4_moe_route_f32(const void *logits,
                                  const void *bias,
                                  const void *tid2eid,
                                  const void *token_ids,
                                  int tokens,
                                  int n_experts,
                                  int topk,
                                  int tp_size,
                                  int tp_rank,
                                  int hash_mode,
                                  int renormalize,
                                  float routed_scale,
                                  int rows_cap,
                                  int *chosen_id,
                                  float *chosen_w,
                                  int *counts,
                                  int *row_token,
                                  float *row_weight,
                                  float *mix,
                                  void *stream) {
    const int local_experts = tp_size > 0 ? n_experts / tp_size : 0;
    if (tokens <= 0 || n_experts <= 0 || topk <= 0 || topk > kRouterMaxTopK
        || tp_size <= 0 || n_experts % tp_size != 0 || local_experts > 64
        || rows_cap < tokens * topk || n_experts > 4096) {
        return -1;
    }
    if (hash_mode && (tid2eid == nullptr || token_ids == nullptr)) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const size_t shared = static_cast<size_t>(2 * n_experts) * sizeof(float);
    router_topk_kernel<<<tokens, kRouterThreads, shared, s>>>(
        static_cast<const float *>(logits),
        static_cast<const float *>(bias),
        static_cast<const long long *>(tid2eid),
        static_cast<const long long *>(token_ids),
        tokens,
        n_experts,
        topk,
        hash_mode,
        tp_size,
        tp_rank,
        chosen_id,
        chosen_w,
        counts);
    router_emit_kernel<<<1, 1, 0, s>>>(chosen_id,
                                       chosen_w,
                                       tokens,
                                       topk,
                                       tp_size,
                                       tp_rank,
                                       renormalize,
                                       routed_scale,
                                       local_experts,
                                       rows_cap,
                                       counts,
                                       row_token,
                                       row_weight,
                                       mix);
    return 0;
}

// out_bf16 selects the store type (1 = bf16, 0 = fp16). Rows past the sum of
// counts in `out` are left untouched, so the caller must zero them.
extern "C" int dsv4_group_gemm_counts(void *out,
                                      const void *input,
                                      const void *weight,
                                      const void *input_scale,
                                      const void *weight_scale,
                                      const void *counts,
                                      int experts,
                                      int rows_cap,
                                      int n,
                                      int k,
                                      int k_packed,
                                      int out_bf16,
                                      void *stream) {
    if (experts <= 0 || n <= 0 || k <= 0 || k_packed * 4 < k || rows_cap < 0) {
        return -1;
    }
    const int threads = kGroupWarps * 32;
    const dim3 grid(static_cast<unsigned>((n + kGroupWarps - 1) / kGroupWarps));
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (out_bf16 != 0) {
        group_gemm_kernel<__nv_bfloat16><<<grid, threads, 0, s>>>(
            static_cast<__nv_bfloat16 *>(out),
            static_cast<const int8_t *>(input),
            static_cast<const int8_t *>(weight),
            static_cast<const float *>(input_scale),
            static_cast<const float *>(weight_scale),
            static_cast<const int *>(counts),
            experts, n, k, k_packed);
    } else {
        group_gemm_kernel<__half><<<grid, threads, 0, s>>>(
            static_cast<__half *>(out),
            static_cast<const int8_t *>(input),
            static_cast<const int8_t *>(weight),
            static_cast<const float *>(input_scale),
            static_cast<const float *>(weight_scale),
            static_cast<const int *>(counts),
            experts, n, k, k_packed);
    }
    return 0;
}

// state points at the first row of the slab the emit positions live in; row
// indices inside the kernel are therefore (pos - slab_lo).
extern "C" int dsv4_compress_emit_f32(const void *state,
                                      const void *emit_pos,
                                      int n_emit,
                                      int slab_lo,
                                      int ratio,
                                      int n_ctx,
                                      int head,
                                      int width,
                                      int rope_dim,
                                      const void *norm_weight,
                                      const void *inv_freq,
                                      float eps,
                                      void *out,
                                      void *stream) {
    if (n_emit <= 0 || ratio <= 0 || n_ctx <= 0 || head <= 0 || head > 8192
        || width <= 0 || rope_dim <= 0 || rope_dim > head || (rope_dim & 1) != 0) {
        return -1;
    }
    const size_t shared = static_cast<size_t>(head) * sizeof(float);
    if (shared > 48 * 1024) {
        return -1;
    }
    compress_emit_kernel<<<n_emit, kEmitThreads, shared, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(state),
        static_cast<const int *>(emit_pos),
        n_emit,
        slab_lo,
        ratio,
        n_ctx,
        head,
        width,
        head - rope_dim,
        rope_dim,
        static_cast<const float *>(norm_weight),
        static_cast<const float *>(inv_freq),
        eps,
        static_cast<float *>(out));
    return 0;
}

extern "C" int dsv4_hc_head_f32(const void *mixes,
                                const void *sumsq,
                                const void *scale,
                                const void *base,
                                const void *residual,
                                void *out,
                                int tokens,
                                int hc,
                                int hidden,
                                float denom_count,
                                float rms_eps,
                                float hc_eps,
                                void *stream) {
    if (tokens <= 0 || hc <= 0 || hc > kMaxHc || hidden <= 0
        || base == nullptr || residual == nullptr || out == nullptr) {
        return -1;
    }
    hc_head_kernel<<<tokens, kHcHeadThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const float *>(mixes),
        static_cast<const float *>(sumsq),
        static_cast<const float *>(scale),
        static_cast<const float *>(base),
        static_cast<const float *>(residual),
        static_cast<float *>(out),
        tokens,
        hc,
        hidden,
        denom_count,
        rms_eps,
        hc_eps);
    return 0;
}


// out[t, c, :] = sum_j comb[t, j, c] * residual[t, j, :] + post[t, c] * x[t, :]
// Tiles hidden across blockIdx.y so even tokens==1 saturates all SMs, and uses
// vectorized bfloat162 loads/stores for BF16.
constexpr int kMhcPostThreads = 256;
constexpr int kMhcPostTileBf16 = 512; // 256 threads * 2 bf16

__global__ void mhc_post_bf16_kernel(const __nv_bfloat16 *__restrict__ residual,
                                     const __nv_bfloat16 *__restrict__ x,
                                     const float *__restrict__ post,
                                     const float *__restrict__ comb,
                                     __nv_bfloat16 *__restrict__ out,
                                     int hc,
                                     int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    const int d_base = static_cast<int>(blockIdx.y) * kMhcPostTileBf16 + static_cast<int>(threadIdx.x) * 2;
    if (d_base >= hidden) {
        return;
    }
    const __nv_bfloat16 *res = residual + static_cast<long long>(t) * hc * hidden;
    const __nv_bfloat16 *xt = x + static_cast<long long>(t) * hidden;
    __nv_bfloat16 *o = out + static_cast<long long>(t) * hc * hidden;
    const float *post_t = post + static_cast<long long>(t) * hc;
    const float *comb_t = comb + static_cast<long long>(t) * hc * hc;

    __shared__ float sh_post[kMaxHc];
    __shared__ float sh_comb[kMaxHc * kMaxHc];
    if (static_cast<int>(threadIdx.x) < hc) {
        sh_post[threadIdx.x] = post_t[threadIdx.x];
    }
    if (static_cast<int>(threadIdx.x) < hc * hc) {
        sh_comb[threadIdx.x] = comb_t[threadIdx.x];
    }
    __syncthreads();

    if (d_base + 1 < hidden && (hidden & 1) == 0) {
        const float2 xv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(xt + d_base));
        if (hc == 4) {
            float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res + 0LL * hidden + d_base));
            float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res + 1LL * hidden + d_base));
            float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res + 2LL * hidden + d_base));
            float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res + 3LL * hidden + d_base));
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                const float p = sh_post[c];
                const float a0 = p * xv.x + sh_comb[0 * 4 + c] * r0.x + sh_comb[1 * 4 + c] * r1.x
                               + sh_comb[2 * 4 + c] * r2.x + sh_comb[3 * 4 + c] * r3.x;
                const float a1 = p * xv.y + sh_comb[0 * 4 + c] * r0.y + sh_comb[1 * 4 + c] * r1.y
                               + sh_comb[2 * 4 + c] * r2.y + sh_comb[3 * 4 + c] * r3.y;
                *reinterpret_cast<__nv_bfloat162 *>(o + static_cast<long long>(c) * hidden + d_base) =
                    __floats2bfloat162_rn(a0, a1);
            }
        } else {
            float r0[kMaxHc], r1[kMaxHc];
            for (int j = 0; j < hc; ++j) {
                float2 rv = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res + static_cast<long long>(j) * hidden + d_base));
                r0[j] = rv.x;
                r1[j] = rv.y;
            }
            for (int c = 0; c < hc; ++c) {
                float a0 = sh_post[c] * xv.x;
                float a1 = sh_post[c] * xv.y;
                for (int j = 0; j < hc; ++j) {
                    const float w = sh_comb[j * hc + c];
                    a0 += w * r0[j];
                    a1 += w * r1[j];
                }
                *reinterpret_cast<__nv_bfloat162 *>(o + static_cast<long long>(c) * hidden + d_base) =
                    __floats2bfloat162_rn(a0, a1);
            }
        }
    } else {
        for (int off = 0; off < 2 && d_base + off < hidden; ++off) {
            const int d = d_base + off;
            float r[kMaxHc];
            for (int j = 0; j < hc; ++j) {
                r[j] = __bfloat162float(res[static_cast<long long>(j) * hidden + d]);
            }
            const float xv = __bfloat162float(xt[d]);
            for (int c = 0; c < hc; ++c) {
                float acc = sh_post[c] * xv;
                for (int j = 0; j < hc; ++j) {
                    acc += sh_comb[j * hc + c] * r[j];
                }
                o[static_cast<long long>(c) * hidden + d] = __float2bfloat16(acc);
            }
        }
    }
}

template <typename T>
__global__ void mhc_post_kernel(const T *__restrict__ residual,
                                const T *__restrict__ x,
                                const float *__restrict__ post,
                                const float *__restrict__ comb,
                                T *__restrict__ out,
                                int hc,
                                int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    const int d = static_cast<int>(blockIdx.y) * kMhcPostThreads + static_cast<int>(threadIdx.x);
    if (d >= hidden) {
        return;
    }
    const T *res = residual + static_cast<long long>(t) * hc * hidden;
    const T *xt = x + static_cast<long long>(t) * hidden;
    T *o = out + static_cast<long long>(t) * hc * hidden;
    const float *post_t = post + static_cast<long long>(t) * hc;
    const float *comb_t = comb + static_cast<long long>(t) * hc * hc;

    __shared__ float sh_post[kMaxHc];
    __shared__ float sh_comb[kMaxHc * kMaxHc];
    if (static_cast<int>(threadIdx.x) < hc) {
        sh_post[threadIdx.x] = post_t[threadIdx.x];
    }
    if (static_cast<int>(threadIdx.x) < hc * hc) {
        sh_comb[threadIdx.x] = comb_t[threadIdx.x];
    }
    __syncthreads();

    float r[kMaxHc];
    for (int j = 0; j < hc; ++j) {
        r[j] = to_f32<T>(res[static_cast<long long>(j) * hidden + d]);
    }
    const float xv = to_f32<T>(xt[d]);
    for (int c = 0; c < hc; ++c) {
        float acc = sh_post[c] * xv;
        for (int j = 0; j < hc; ++j) {
            acc += sh_comb[j * hc + c] * r[j];
        }
        o[static_cast<long long>(c) * hidden + d] = from_f32<T>(acc);
    }
}

extern "C" int dsv4_mhc_post(const void *residual,
                             const void *x,
                             const void *post,
                             const void *comb,
                             void *out,
                             int tokens,
                             int hc,
                             int hidden,
                             int elem_width,
                             void *stream) {
    if (tokens <= 0 || hc <= 0 || hc > kMaxHc || hidden <= 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (elem_width == 2) {
        const int blocks_y = (hidden + kMhcPostTileBf16 - 1) / kMhcPostTileBf16;
        mhc_post_bf16_kernel<<<dim3(tokens, blocks_y), kMhcPostThreads, 0, s>>>(
            static_cast<const __nv_bfloat16 *>(residual),
            static_cast<const __nv_bfloat16 *>(x),
            static_cast<const float *>(post),
            static_cast<const float *>(comb),
            static_cast<__nv_bfloat16 *>(out),
            hc,
            hidden);
    } else if (elem_width == 4) {
        const int blocks_y = (hidden + kMhcPostThreads - 1) / kMhcPostThreads;
        mhc_post_kernel<float><<<dim3(tokens, blocks_y), kMhcPostThreads, 0, s>>>(
            static_cast<const float *>(residual),
            static_cast<const float *>(x),
            static_cast<const float *>(post),
            static_cast<const float *>(comb),
            static_cast<float *>(out),
            hc,
            hidden);
    } else {
        return -1;
    }
    return 0;
}


// Gathers each token's [sliding window | compressed prefix] rows into `packed`
// in one launch, parallelized across rows (blockIdx.y) with 128-bit uint4 copies.
constexpr int kPackThreads = 256;
constexpr int kPackRowBlocks = 16;

__global__ void attn_pack_kernel(uint32_t *__restrict__ packed,
                                 const uint32_t *__restrict__ swa,
                                 const uint32_t *__restrict__ compressed,
                                 const int *__restrict__ meta,
                                 int tokens,
                                 int words,
                                 int has_compressed) {
    const int t = static_cast<int>(blockIdx.x);
    const int by = static_cast<int>(blockIdx.y);
    const int ny = static_cast<int>(gridDim.y);
    const int *starts = meta;
    const int *swa_at = meta + tokens;
    const int *swa_n = meta + 2 * tokens;
    const int *cmp_at = meta + 3 * tokens;
    const int *cmp_n = meta + 4 * tokens;
    const int dst_base = starts[t];
    const int n_swa = swa_n[t];
    const int a_swa = swa_at[t];
    const bool use_vec4 = (words & 3) == 0;
    const int words4 = words >> 2;

    for (int r = by; r < n_swa; r += ny) {
        const uint32_t *src = swa + static_cast<long long>(a_swa + r) * words;
        uint32_t *dst = packed + static_cast<long long>(dst_base + r) * words;
        if (use_vec4) {
            const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
            uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
            for (int w = static_cast<int>(threadIdx.x); w < words4; w += kPackThreads) {
                dst4[w] = src4[w];
            }
        } else {
            for (int w = static_cast<int>(threadIdx.x); w < words; w += kPackThreads) {
                dst[w] = src[w];
            }
        }
    }
    if (has_compressed == 0) {
        return;
    }
    const int n_cmp = cmp_n[t];
    const int a_cmp = cmp_at[t];
    for (int r = by; r < n_cmp; r += ny) {
        const uint32_t *src = compressed + static_cast<long long>(a_cmp + r) * words;
        uint32_t *dst = packed + static_cast<long long>(dst_base + n_swa + r) * words;
        if (use_vec4) {
            const uint4 *src4 = reinterpret_cast<const uint4 *>(src);
            uint4 *dst4 = reinterpret_cast<uint4 *>(dst);
            for (int w = static_cast<int>(threadIdx.x); w < words4; w += kPackThreads) {
                dst4[w] = src4[w];
            }
        } else {
            for (int w = static_cast<int>(threadIdx.x); w < words; w += kPackThreads) {
                dst[w] = src[w];
            }
        }
    }
}

extern "C" int dsv4_attn_pack(void *packed,
                               const void *swa,
                               const void *compressed,
                               const void *meta,
                               int tokens,
                               int words,
                               int has_compressed,
                               void *stream) {
    if (tokens <= 0 || words <= 0 || meta == nullptr) {
        return -1;
    }
    attn_pack_kernel<<<dim3(tokens, kPackRowBlocks), kPackThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<uint32_t *>(packed),
        static_cast<const uint32_t *>(swa),
        static_cast<const uint32_t *>(compressed),
        static_cast<const int *>(meta),
        tokens,
        words,
        has_compressed ? 1 : 0);
    return 0;
}

// --- Fused SwiGLU-clamp (replaces 7 elementwise kernels in deepseek_v4_runtime) ---
__device__ __forceinline__ float swiglu_clamp_val(float g, float u, float limit) {
    const float gc = fminf(g, limit);
    const float uc = fminf(fmaxf(u, -limit), limit);
    const float sg = gc / (1.0f + expf(-gc));
    return sg * uc;
}

__device__ __forceinline__ int8_t quant_i8_sym(float v, float inv_scale) {
    const float qf = v * inv_scale;
    int q = static_cast<int>(qf >= 0.0f ? floorf(qf + 0.5f) : ceilf(qf - 0.5f));
    q = max(-127, min(127, q));
    return static_cast<int8_t>(q);
}

__global__ void swiglu_clamp_bf16_kernel(const __nv_bfloat16 *__restrict__ gate,
                                         const __nv_bfloat16 *__restrict__ up,
                                         __nv_bfloat16 *__restrict__ out,
                                         long long numel,
                                         float limit) {
    const long long idx = (static_cast<long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 2;
    if (idx + 1 < numel) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(gate + idx));
        const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(up + idx));
        const float o0 = swiglu_clamp_val(g2.x, u2.x, limit);
        const float o1 = swiglu_clamp_val(g2.y, u2.y, limit);
        *reinterpret_cast<__nv_bfloat162 *>(out + idx) = __floats2bfloat162_rn(o0, o1);
    } else if (idx < numel) {
        out[idx] = __float2bfloat16(swiglu_clamp_val(__bfloat162float(gate[idx]), __bfloat162float(up[idx]), limit));
    }
}

extern "C" int dsv4_swiglu_clamp_bf16(const void *gate,
                                      const void *up,
                                      void *out,
                                      long long numel,
                                      float limit,
                                      void *stream) {
    if (numel <= 0) {
        return 0;
    }
    const long long pairs = (numel + 1) / 2;
    constexpr int threads = 256;
    const long long blocks = (pairs + threads - 1) / threads;
    swiglu_clamp_bf16_kernel<<<static_cast<unsigned>(blocks), threads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(gate),
        static_cast<const __nv_bfloat16 *>(up),
        static_cast<__nv_bfloat16 *>(out),
        numel,
        limit);
    return 0;
}

// --- Fused SwiGLU-clamp + per-channel symmetric INT8 quantization ---
// Replaces 7 swiglu_clamp kernels + per_channel_quant_i8 (8 kernels -> 1).
constexpr int kSwigluQuantThreads = 256;

__global__ void swiglu_clamp_quant_i8_bf16_kernel(const __nv_bfloat16 *__restrict__ gate,
                                                  const __nv_bfloat16 *__restrict__ up,
                                                  int8_t *__restrict__ out_i8,
                                                  float *__restrict__ out_scale,
                                                  int rows,
                                                  int cols,
                                                  float limit) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) {
        return;
    }
    extern __shared__ float sh_vals[]; // [cols]
    __shared__ float sh_max[8];        // 8 sub-warps of 32

    const __nv_bfloat16 *g_row = gate + static_cast<long long>(row) * cols;
    const __nv_bfloat16 *u_row = up + static_cast<long long>(row) * cols;
    int8_t *q_row = out_i8 + static_cast<long long>(row) * cols;

    float local_max = 0.0f;
    const int pairs = cols >> 1;
    for (int p = static_cast<int>(threadIdx.x); p < pairs; p += kSwigluQuantThreads) {
        const float2 g2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(g_row + p * 2));
        const float2 u2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(u_row + p * 2));
        // Round through bf16 to stay numerically identical to unfused swiglu_clamp + quant.
        const float o0 = __bfloat162float(__float2bfloat16(swiglu_clamp_val(g2.x, u2.x, limit)));
        const float o1 = __bfloat162float(__float2bfloat16(swiglu_clamp_val(g2.y, u2.y, limit)));
        sh_vals[p * 2] = o0;
        sh_vals[p * 2 + 1] = o1;
        local_max = fmaxf(local_max, fmaxf(fabsf(o0), fabsf(o1)));
    }
    if ((cols & 1) != 0 && threadIdx.x == 0) {
        const float o = __bfloat162float(__float2bfloat16(
            swiglu_clamp_val(__bfloat162float(g_row[cols - 1]), __bfloat162float(u_row[cols - 1]), limit)));
        sh_vals[cols - 1] = o;
        local_max = fmaxf(local_max, fabsf(o));
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 32));
    }
    if (lane == 0) {
        sh_max[warp] = local_max;
    }
    __syncthreads();

    float row_max = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        row_max = fmaxf(row_max, sh_max[w]);
    }
    float scale = row_max / 127.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    const float inv_scale = 1.0f / scale;
    if (threadIdx.x == 0) {
        out_scale[row] = scale;
    }

    for (int d = static_cast<int>(threadIdx.x); d < cols; d += kSwigluQuantThreads) {
        q_row[d] = quant_i8_sym(sh_vals[d], inv_scale);
    }
}

extern "C" int dsv4_swiglu_clamp_quant_i8_bf16(const void *gate,
                                               const void *up,
                                               void *out_i8,
                                               void *out_scale,
                                               int rows,
                                               int cols,
                                               float limit,
                                               void *stream) {
    if (rows <= 0 || cols <= 0 || cols > 8192) {
        return -1;
    }
    const size_t shared = static_cast<size_t>(cols) * sizeof(float);
    swiglu_clamp_quant_i8_bf16_kernel<<<rows, kSwigluQuantThreads, shared, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(gate),
        static_cast<const __nv_bfloat16 *>(up),
        static_cast<int8_t *>(out_i8),
        static_cast<float *>(out_scale),
        rows,
        cols,
        limit);
    return 0;
}

// --- Fused MoE weighted scatter-add (replaces zeros + cast(mix) + matmul) ---
constexpr int kScatterThreads = 256;
constexpr int kScatterTileBf16 = 512; // 256 * 2 bf16

__global__ void moe_scatter_add_bf16_kernel(const __nv_bfloat16 *__restrict__ down,
                                            const int *__restrict__ row_token,
                                            const float *__restrict__ row_weight,
                                            const int *__restrict__ counts,
                                            __nv_bfloat16 *__restrict__ out,
                                            int tokens,
                                            int experts,
                                            int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    const int d_base = static_cast<int>(blockIdx.y) * kScatterTileBf16 + static_cast<int>(threadIdx.x) * 2;
    if (t >= tokens || d_base >= hidden) {
        return;
    }
    __shared__ int sh_total_rows;
    if (threadIdx.x == 0) {
        int tot = 0;
        for (int e = 0; e < experts; ++e) {
            tot += counts[e];
        }
        sh_total_rows = tot;
    }
    __syncthreads();

    const int total_rows = sh_total_rows;
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    const bool vec2 = (d_base + 1 < hidden) && ((hidden & 1) == 0);
    for (int r = 0; r < total_rows; ++r) {
        if (row_token[r] == t) {
            const float w = row_weight[r];
            const __nv_bfloat16 *src = down + static_cast<long long>(r) * hidden + d_base;
            if (vec2) {
                const float2 v = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(src));
                acc0 += w * v.x;
                acc1 += w * v.y;
            } else {
                acc0 += w * __bfloat162float(src[0]);
                if (d_base + 1 < hidden) {
                    acc1 += w * __bfloat162float(src[1]);
                }
            }
        }
    }
    __nv_bfloat16 *dst = out + static_cast<long long>(t) * hidden + d_base;
    if (vec2) {
        *reinterpret_cast<__nv_bfloat162 *>(dst) = __floats2bfloat162_rn(acc0, acc1);
    } else {
        dst[0] = __float2bfloat16(acc0);
        if (d_base + 1 < hidden) {
            dst[1] = __float2bfloat16(acc1);
        }
    }
}

extern "C" int dsv4_moe_scatter_add_bf16(const void *down,
                                         const void *row_token,
                                         const void *row_weight,
                                         const void *counts,
                                         void *out,
                                         int tokens,
                                         int experts,
                                         int hidden,
                                         void *stream) {
    if (tokens <= 0 || experts <= 0 || hidden <= 0) {
        return -1;
    }
    const int blocks_y = (hidden + kScatterTileBf16 - 1) / kScatterTileBf16;
    moe_scatter_add_bf16_kernel<<<dim3(tokens, blocks_y), kScatterThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(down),
        static_cast<const int *>(row_token),
        static_cast<const float *>(row_weight),
        static_cast<const int *>(counts),
        static_cast<__nv_bfloat16 *>(out),
        tokens,
        experts,
        hidden);
    return 0;
}

// --- Fused mHC projection + sumsq (replaces cast(F32) + cublas GEMM + row_sumsq) ---
constexpr int kMhcProjThreads = 256; // 8 sub-warps * 32 lanes

__global__ void mhc_proj_sumsq_bf16_kernel(const __nv_bfloat16 *__restrict__ x,
                                           const float *__restrict__ fn_rowmajor,
                                           float *__restrict__ gemm_out,
                                           float *__restrict__ sumsq_out,
                                           int tokens,
                                           int mix,
                                           int dim) {
    const int b = static_cast<int>(blockIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= tokens || b > mix) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const __nv_bfloat16 *x_row = x + static_cast<long long>(t) * dim;

    float acc = 0.0f;
    const bool vec8 = ((dim & 7) == 0)
        && ((reinterpret_cast<uintptr_t>(x_row) & 15u) == 0u)
        && (b == mix || ((reinterpret_cast<uintptr_t>(fn_rowmajor + static_cast<long long>(b) * dim) & 15u) == 0u));

    if (b == mix) {
        if (vec8) {
            const uint4 *x4 = reinterpret_cast<const uint4 *>(x_row);
            const int n8 = dim >> 3;
            for (int i = tid; i < n8; i += kMhcProjThreads) {
                const uint4 raw = x4[i];
                const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(bp[j]);
                    acc = fmaf(f.x, f.x, acc);
                    acc = fmaf(f.y, f.y, acc);
                }
            }
        } else {
            for (int i = tid; i < dim; i += kMhcProjThreads) {
                const float v = __bfloat162float(x_row[i]);
                acc = fmaf(v, v, acc);
            }
        }
    } else {
        const float *f_row = fn_rowmajor + static_cast<long long>(b) * dim;
        if (vec8) {
            const uint4 *x4 = reinterpret_cast<const uint4 *>(x_row);
            const float4 *f4 = reinterpret_cast<const float4 *>(f_row);
            const int n8 = dim >> 3;
            for (int i = tid; i < n8; i += kMhcProjThreads) {
                const uint4 raw = x4[i];
                const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
                const float4 fa = f4[2 * i];
                const float4 fb = f4[2 * i + 1];
                const float2 v0 = __bfloat1622float2(bp[0]);
                const float2 v1 = __bfloat1622float2(bp[1]);
                const float2 v2 = __bfloat1622float2(bp[2]);
                const float2 v3 = __bfloat1622float2(bp[3]);
                acc = fmaf(v0.x, fa.x, acc);
                acc = fmaf(v0.y, fa.y, acc);
                acc = fmaf(v1.x, fa.z, acc);
                acc = fmaf(v1.y, fa.w, acc);
                acc = fmaf(v2.x, fb.x, acc);
                acc = fmaf(v2.y, fb.y, acc);
                acc = fmaf(v3.x, fb.z, acc);
                acc = fmaf(v3.y, fb.w, acc);
            }
        } else {
            for (int i = tid; i < dim; i += kMhcProjThreads) {
                acc = fmaf(__bfloat162float(x_row[i]), f_row[i], acc);
            }
        }
    }

#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        acc += __shfl_xor_sync(0xFFFFFFFFu, acc, off, 32);
    }
    __shared__ float sh_red[8];
    if (lane == 0) {
        sh_red[warp] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            total += sh_red[w];
        }
        if (b == mix) {
            sumsq_out[t] = total;
        } else {
            gemm_out[static_cast<long long>(t) * mix + b] = total;
        }
    }
}

extern "C" int dsv4_mhc_proj_sumsq_bf16(const void *x_bf16,
                                        const void *fn_rowmajor_f32,
                                        void *gemm_out_f32,
                                        void *sumsq_out_f32,
                                        int tokens,
                                        int mix,
                                        int dim,
                                        void *stream) {
    if (tokens <= 0 || mix <= 0 || dim <= 0) {
        return -1;
    }
    mhc_proj_sumsq_bf16_kernel<<<dim3(mix + 1, tokens), kMhcProjThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(x_bf16),
        static_cast<const float *>(fn_rowmajor_f32),
        static_cast<float *>(gemm_out_f32),
        static_cast<float *>(sumsq_out_f32),
        tokens,
        mix,
        dim);
    return 0;
}

// --- Fused mHC pre-mix input (replaces cast(F32) + batched matmul + cast(BF16)) ---
constexpr int kMhcMixThreads = 256;
constexpr int kMhcMixTile = 512; // 256 threads * 2 bf16

__global__ void mhc_mix_input_bf16_kernel(const __nv_bfloat16 *__restrict__ residual,
                                          const float *__restrict__ pre,
                                          __nv_bfloat16 *__restrict__ out,
                                          int tokens,
                                          int hc,
                                          int hidden) {
    const int d_base = static_cast<int>(blockIdx.x) * kMhcMixTile + static_cast<int>(threadIdx.x) * 2;
    const int t = static_cast<int>(blockIdx.y);
    if (t >= tokens || d_base >= hidden) {
        return;
    }
    const float *p = pre + static_cast<long long>(t) * hc;
    const __nv_bfloat16 *res_t = residual + static_cast<long long>(t) * hc * hidden + d_base;
    __nv_bfloat16 *dst = out + static_cast<long long>(t) * hidden + d_base;
    const bool vec2 = (d_base + 1 < hidden) && ((hidden & 1) == 0);
    if (vec2) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        if (hc == 4) {
            const float w0 = p[0], w1 = p[1], w2 = p[2], w3 = p[3];
            const float2 r0 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res_t));
            const float2 r1 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res_t + hidden));
            const float2 r2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res_t + 2LL * hidden));
            const float2 r3 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res_t + 3LL * hidden));
            acc0 = w0 * r0.x + w1 * r1.x + w2 * r2.x + w3 * r3.x;
            acc1 = w0 * r0.y + w1 * r1.y + w2 * r2.y + w3 * r3.y;
        } else {
            for (int c = 0; c < hc; ++c) {
                const float w = p[c];
                const float2 r = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162 *>(res_t + static_cast<long long>(c) * hidden));
                acc0 = fmaf(w, r.x, acc0);
                acc1 = fmaf(w, r.y, acc1);
            }
        }
        *reinterpret_cast<__nv_bfloat162 *>(dst) = __floats2bfloat162_rn(acc0, acc1);
    } else {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int c = 0; c < hc; ++c) {
            const float w = p[c];
            acc0 = fmaf(w, __bfloat162float(res_t[static_cast<long long>(c) * hidden]), acc0);
            if (d_base + 1 < hidden) {
                acc1 = fmaf(w, __bfloat162float(res_t[static_cast<long long>(c) * hidden + 1]), acc1);
            }
        }
        dst[0] = __float2bfloat16(acc0);
        if (d_base + 1 < hidden) {
            dst[1] = __float2bfloat16(acc1);
        }
    }
}

extern "C" int dsv4_mhc_mix_input_bf16(const void *residual_bf16,
                                       const void *pre_f32,
                                       void *out_bf16,
                                       int tokens,
                                       int hc,
                                       int hidden,
                                       void *stream) {
    if (tokens <= 0 || hc <= 0 || hidden <= 0) {
        return -1;
    }
    const int blocks_x = (hidden + kMhcMixTile - 1) / kMhcMixTile;
    mhc_mix_input_bf16_kernel<<<dim3(blocks_x, tokens), kMhcMixThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(residual_bf16),
        static_cast<const float *>(pre_f32),
        static_cast<__nv_bfloat16 *>(out_bf16),
        tokens,
        hc,
        hidden);
    return 0;
}

// --- Fused W1 + W3 + SwiGLU-Clamp W4A8 Group GEMM (reads act_i8 once!) ---
__device__ __forceinline__ float w13_swiglu_clamp_f32(float g, float u, float limit) {
    const float gc = fminf(g, limit);
    const float uc = fminf(fmaxf(u, -limit), limit);
    return (gc / (1.0f + expf(-gc))) * uc;
}

template <int MRows>
__device__ __forceinline__ void group_w13_swiglu_fixed(__nv_bfloat16 *__restrict__ out,
                                                       const int8_t *__restrict__ input,
                                                       const uint32_t *__restrict__ packed1,
                                                       const uint32_t *__restrict__ packed3,
                                                       const float *__restrict__ input_scale,
                                                       float w1_scale,
                                                       float w3_scale,
                                                       float limit,
                                                       int row0,
                                                       int col,
                                                       int n,
                                                       int k,
                                                       int words,
                                                       int lane) {
    int acc1[MRows];
    int acc3[MRows];
#pragma unroll
    for (int m = 0; m < MRows; ++m) {
        acc1[m] = 0;
        acc3[m] = 0;
    }
    for (int wi = lane * 4; wi < words; wi += 128) {
        const uint4 w1_4 = *reinterpret_cast<const uint4 *>(packed1 + wi);
        const int w1lo0 = group_unpack_lo_s8x4(w1_4.x);
        const int w1hi0 = group_unpack_hi_s8x4(w1_4.x);
        const int w1lo1 = group_unpack_lo_s8x4(w1_4.y);
        const int w1hi1 = group_unpack_hi_s8x4(w1_4.y);
        const int w1lo2 = group_unpack_lo_s8x4(w1_4.z);
        const int w1hi2 = group_unpack_hi_s8x4(w1_4.z);
        const int w1lo3 = group_unpack_lo_s8x4(w1_4.w);
        const int w1hi3 = group_unpack_hi_s8x4(w1_4.w);

        const uint4 w3_4 = *reinterpret_cast<const uint4 *>(packed3 + wi);
        const int w3lo0 = group_unpack_lo_s8x4(w3_4.x);
        const int w3hi0 = group_unpack_hi_s8x4(w3_4.x);
        const int w3lo1 = group_unpack_lo_s8x4(w3_4.y);
        const int w3hi1 = group_unpack_hi_s8x4(w3_4.y);
        const int w3lo2 = group_unpack_lo_s8x4(w3_4.z);
        const int w3hi2 = group_unpack_hi_s8x4(w3_4.z);
        const int w3lo3 = group_unpack_lo_s8x4(w3_4.w);
        const int w3hi3 = group_unpack_hi_s8x4(w3_4.w);

        const int base_k = wi * 8;
#pragma unroll
        for (int m = 0; m < MRows; ++m) {
            const int8_t *arow = input + static_cast<long long>(row0 + m) * k + base_k;
            const uint4 alo = *reinterpret_cast<const uint4 *>(arow);
            const uint4 ahi = *reinterpret_cast<const uint4 *>(arow + 16);
            int s1 = acc1[m];
            s1 = __dp4a(w1lo0, static_cast<int>(alo.x), s1);
            s1 = __dp4a(w1hi0, static_cast<int>(ahi.x), s1);
            s1 = __dp4a(w1lo1, static_cast<int>(alo.y), s1);
            s1 = __dp4a(w1hi1, static_cast<int>(ahi.y), s1);
            s1 = __dp4a(w1lo2, static_cast<int>(alo.z), s1);
            s1 = __dp4a(w1hi2, static_cast<int>(ahi.z), s1);
            s1 = __dp4a(w1lo3, static_cast<int>(alo.w), s1);
            s1 = __dp4a(w1hi3, static_cast<int>(ahi.w), s1);
            acc1[m] = s1;

            int s3 = acc3[m];
            s3 = __dp4a(w3lo0, static_cast<int>(alo.x), s3);
            s3 = __dp4a(w3hi0, static_cast<int>(ahi.x), s3);
            s3 = __dp4a(w3lo1, static_cast<int>(alo.y), s3);
            s3 = __dp4a(w3hi1, static_cast<int>(ahi.y), s3);
            s3 = __dp4a(w3lo2, static_cast<int>(alo.z), s3);
            s3 = __dp4a(w3hi2, static_cast<int>(ahi.z), s3);
            s3 = __dp4a(w3lo3, static_cast<int>(alo.w), s3);
            s3 = __dp4a(w3hi3, static_cast<int>(ahi.w), s3);
            acc3[m] = s3;
        }
    }
#pragma unroll
    for (int m = 0; m < MRows; ++m) {
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            acc1[m] += __shfl_down_sync(0xFFFFFFFFu, acc1[m], off, 32);
            acc3[m] += __shfl_down_sync(0xFFFFFFFFu, acc3[m], off, 32);
        }
        if (lane == 0) {
            const float isc = 18.0f * input_scale[row0 + m];
            const float g = static_cast<float>(acc1[m]) * (isc * w1_scale);
            const float u = static_cast<float>(acc3[m]) * (isc * w3_scale);
            out[static_cast<long long>(row0 + m) * n + col] = __float2bfloat16(w13_swiglu_clamp_f32(g, u, limit));
        }
    }
}

__global__ void group_gemm_w13_swiglu_bf16_kernel(__nv_bfloat16 *__restrict__ out,
                                                  const int8_t *__restrict__ input,
                                                  const int8_t *__restrict__ w1,
                                                  const int8_t *__restrict__ w3,
                                                  const float *__restrict__ input_scale,
                                                  const float *__restrict__ w1_scale,
                                                  const float *__restrict__ w3_scale,
                                                  const int *__restrict__ counts,
                                                  int experts,
                                                  int n,
                                                  int k,
                                                  int k_packed,
                                                  float limit) {
    __shared__ int sh_active_expert[64];
    __shared__ int sh_active_row0[64];
    __shared__ int sh_active_rows[64];
    __shared__ int sh_num_active;
    if (threadIdx.x == 0) {
        int row_off = 0;
        int na = 0;
        for (int e = 0; e < experts; ++e) {
            const int c = counts[e];
            if (c > 0) {
                sh_active_expert[na] = e;
                sh_active_row0[na] = row_off;
                sh_active_rows[na] = c;
                ++na;
                row_off += c;
            }
        }
        sh_num_active = na;
    }
    __syncthreads();

    const int num_active = sh_num_active;
    if (num_active == 0) {
        return;
    }

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col = static_cast<int>(blockIdx.x) * kGroupWarps + warp;
    if (col >= n) {
        return;
    }
    const int words = k_packed / 4;

    for (int idx = 0; idx < num_active; ++idx) {
        const int expert = sh_active_expert[idx];
        const int row0 = sh_active_row0[idx];
        const int rows = sh_active_rows[idx];

        const uint32_t *p1 = reinterpret_cast<const uint32_t *>(
            w1 + (static_cast<long long>(expert) * n + col) * k_packed);
        const uint32_t *p3 = reinterpret_cast<const uint32_t *>(
            w3 + (static_cast<long long>(expert) * n + col) * k_packed);
        const float ws1 = w1_scale[static_cast<long long>(expert) * n + col];
        const float ws3 = w3_scale[static_cast<long long>(expert) * n + col];

        for (int m0 = 0; m0 < rows; m0 += 4) {
            const int mrows = min(4, rows - m0);
            const int base_row = row0 + m0;
            switch (mrows) {
            case 1:
                group_w13_swiglu_fixed<1>(out, input, p1, p3, input_scale, ws1, ws3, limit, base_row, col, n, k, words, lane);
                break;
            case 2:
                group_w13_swiglu_fixed<2>(out, input, p1, p3, input_scale, ws1, ws3, limit, base_row, col, n, k, words, lane);
                break;
            case 3:
                group_w13_swiglu_fixed<3>(out, input, p1, p3, input_scale, ws1, ws3, limit, base_row, col, n, k, words, lane);
                break;
            default:
                group_w13_swiglu_fixed<4>(out, input, p1, p3, input_scale, ws1, ws3, limit, base_row, col, n, k, words, lane);
                break;
            }
        }
    }
}

extern "C" int dsv4_group_gemm_w13_swiglu_bf16(void *out,
                                               const void *input,
                                               const void *w1,
                                               const void *w3,
                                               const void *input_scale,
                                               const void *w1_scale,
                                               const void *w3_scale,
                                               const void *counts,
                                               int experts,
                                               int n,
                                               int k,
                                               int k_packed,
                                               float limit,
                                               void *stream) {
    if (experts <= 0 || experts > 64 || n <= 0 || k <= 0 || k_packed * 2 != k || (k_packed & 15) != 0) {
        return -1;
    }
    const int blocks = (n + kGroupWarps - 1) / kGroupWarps;
    group_gemm_w13_swiglu_bf16_kernel<<<blocks, kGroupWarps * 32, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<__nv_bfloat16 *>(out),
        static_cast<const int8_t *>(input),
        static_cast<const int8_t *>(w1),
        static_cast<const int8_t *>(w3),
        static_cast<const float *>(input_scale),
        static_cast<const float *>(w1_scale),
        static_cast<const float *>(w3_scale),
        static_cast<const int *>(counts),
        experts,
        n,
        k,
        k_packed,
        limit);
    return 0;
}

// --- Zero-H2D compressor state write (directly reads GPU ape) ---
__global__ void compress_write_state_bf16_kernel(const __nv_bfloat16 *__restrict__ kv,
                                                 const __nv_bfloat16 *__restrict__ score,
                                                 const float *__restrict__ ape,
                                                 float *__restrict__ state_cache,
                                                 int origin,
                                                 int tokens,
                                                 int ratio,
                                                 int width) {
    const int d = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int t = static_cast<int>(blockIdx.y);
    if (t >= tokens || d >= width) {
        return;
    }
    const int pos = origin + t;
    const int ape_row = pos % ratio;
    float *dst = state_cache + static_cast<long long>(pos) * (2 * width);
    dst[d] = __bfloat162float(kv[static_cast<long long>(t) * width + d]);
    dst[width + d] = __bfloat162float(score[static_cast<long long>(t) * width + d])
        + ape[static_cast<long long>(ape_row) * width + d];
}

extern "C" int dsv4_compress_write_state_bf16(const void *kv_bf16,
                                              const void *score_bf16,
                                              const void *ape_f32,
                                              void *state_cache_f32,
                                              int origin,
                                              int tokens,
                                              int ratio,
                                              int width,
                                              void *stream) {
    if (tokens <= 0 || ratio <= 0 || width <= 0 || origin < 0) {
        return -1;
    }
    constexpr int kThreads = 256;
    const int blocks_x = (width + kThreads - 1) / kThreads;
    compress_write_state_bf16_kernel<<<dim3(blocks_x, tokens), kThreads, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<const __nv_bfloat16 *>(kv_bf16),
        static_cast<const __nv_bfloat16 *>(score_bf16),
        static_cast<const float *>(ape_f32),
        static_cast<float *>(state_cache_f32),
        origin,
        tokens,
        ratio,
        width);
    return 0;
}

// --- Zero-H2D single-token decode attn_pack ---
__global__ void attn_pack_single_kernel(uint32_t *__restrict__ packed,
                                        const uint32_t *__restrict__ swa,
                                        const uint32_t *__restrict__ cmp,
                                        int start,
                                        int swa_at,
                                        int swa_n,
                                        int cmp_at,
                                        int cmp_n,
                                        int row_words,
                                        int has_cmp) {
    const int r_idx = static_cast<int>(blockIdx.x);
    const int total = swa_n + (has_cmp ? cmp_n : 0);
    if (r_idx >= total) {
        return;
    }
    const uint32_t *src = nullptr;
    if (r_idx < swa_n) {
        src = swa + static_cast<long long>(swa_at + r_idx) * row_words;
    } else {
        src = cmp + static_cast<long long>(cmp_at + (r_idx - swa_n)) * row_words;
    }
    uint32_t *dst = packed + static_cast<long long>(start + r_idx) * row_words;
    if ((row_words & 3) == 0) {
        const uint4 *s4 = reinterpret_cast<const uint4 *>(src);
        uint4 *d4 = reinterpret_cast<uint4 *>(dst);
        const int n4 = row_words >> 2;
        for (int i = static_cast<int>(threadIdx.x); i < n4; i += static_cast<int>(blockDim.x)) {
            d4[i] = s4[i];
        }
    } else {
        for (int i = static_cast<int>(threadIdx.x); i < row_words; i += static_cast<int>(blockDim.x)) {
            dst[i] = src[i];
        }
    }
}

extern "C" int dsv4_attn_pack_single(void *packed,
                                     const void *swa,
                                     const void *cmp,
                                     int start,
                                     int swa_at,
                                     int swa_n,
                                     int cmp_at,
                                     int cmp_n,
                                     int row_words,
                                     int has_cmp,
                                     void *stream) {
    const int total = swa_n + (has_cmp ? cmp_n : 0);
    if (total <= 0 || row_words <= 0) {
        return 0;
    }
    attn_pack_single_kernel<<<total, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
        static_cast<uint32_t *>(packed),
        static_cast<const uint32_t *>(swa),
        static_cast<const uint32_t *>(cmp),
        start,
        swa_at,
        swa_n,
        cmp_at,
        cmp_n,
        row_words,
        has_cmp);
    return 0;
}

extern "C" const char *dsv4_kernels_abi_tag(void) {
    return "dsv4-kernels-7";
}
