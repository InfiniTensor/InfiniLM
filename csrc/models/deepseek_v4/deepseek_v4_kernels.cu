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

// One matrix element per lane. Keep the original left-to-right FP32 sum.
template <int stride>
__device__ __forceinline__ float sum4(float x, int first) {
    return __shfl_sync(0xffffffffu, x, first, 16)
         + __shfl_sync(0xffffffffu, x, first + stride, 16)
         + __shfl_sync(0xffffffffu, x, first + 2 * stride, 16)
         + __shfl_sync(0xffffffffu, x, first + 3 * stride, 16);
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
    if (hc == 4) {
        // Four independent 16-lane groups per CoreX warp. Keep tail lanes in
        // all shuffles, duplicating the final input without writing its outputs.
        const int group = blockIdx.x * 4 + threadIdx.x / 16;
        const long long t = group < tokens ? group : tokens - 1;
        const int i = threadIdx.x % 16;
        const int row = (i / 4) * 4, col = i % 4;
        const float rms = rsqrtf(sumsq[t] * inv_count + rms_eps);
        const float *g = gemm + t * 24;
        if (group < tokens && i < 4) {
            float a = (scale[0] * rms) * g[i] + base[i];
            float b = (scale[1] * rms) * g[i + 4] + base[i + 4];
            pre[t * 4 + i] = sigmoid_f(a) + hc_eps;
            post[t * 4 + i] = sigmoid_f(b) * post_alpha;
        }

        float x = (scale[2] * rms) * g[i + 8] + base[i + 8];
        float peak = fmaxf(x, __shfl_xor_sync(0xffffffffu, x, 1, 16));
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, 2, 16));
        x = expf(x - peak);
        x = x * (1.0f / sum4<1>(x, row)) + hc_eps;
        x *= 1.0f / (sum4<4>(x, col) + hc_eps);
        for (int j = 1; j < iters; ++j) {
            x *= 1.0f / (sum4<1>(x, row) + hc_eps);
            x *= 1.0f / (sum4<4>(x, col) + hc_eps);
        }
        if (group < tokens) {
            comb[t * 16 + i] = x;
        }
        return;
    }

    const int t = blockIdx.x;
    if (t >= tokens) {
        return;
    }
    const float rms = rsqrtf(sumsq[t] * inv_count + rms_eps);
    const float *row = gemm + static_cast<long long>(t) * mix;
    float *pre_row = pre + static_cast<long long>(t) * hc;
    float *post_row = post + static_cast<long long>(t) * hc;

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
            out[static_cast<long long>(row0 + m) * n + col] = from_f32<T>(static_cast<float>(acc[m]) * scale);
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
    const int blocks = hc == 4 ? 1 + (tokens - 1) / 4 : tokens;
    mhc_pre_kernel<<<blocks, 64, 0, reinterpret_cast<cudaStream_t>(stream)>>>(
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
                *reinterpret_cast<__nv_bfloat162 *>(o + static_cast<long long>(c) * hidden + d_base) = __floats2bfloat162_rn(a0, a1);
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
                *reinterpret_cast<__nv_bfloat162 *>(o + static_cast<long long>(c) * hidden + d_base) = __floats2bfloat162_rn(a0, a1);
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

namespace {

// BF16 bit order becomes numeric order after reversing negatives. Equal
// signed zeros must share one key for chronological tie breaking.
__device__ __forceinline__ unsigned index_key(unsigned short bits) {
    if ((bits & 0x7fff) == 0) {
        return 0x8000;
    }
    return bits ^ ((bits & 0x8000) ? 0xffff : 0x8000);
}

constexpr int kIndexThreads = 256;

// Inclusive scan for the 256 histogram bins and the output counts. A
// 32-lane subgroup exchanges only its final sum with other subgroups.
__device__ __forceinline__ int index_prefix(int value) {
    constexpr int groups = kIndexThreads / 32;
    __shared__ int totals[groups];
    const int lane = threadIdx.x % 32;
    const int group = threadIdx.x / 32;
#pragma unroll
    for (int offset = 1; offset < 32; offset <<= 1) {
        const int prior = __shfl_up_sync(0xffffffffu, value, offset, 32);
        if (lane >= offset) {
            value += prior;
        }
    }
    if (lane == 31) {
        totals[group] = value;
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < groups; ++i) {
        if (i < group) {
            value += totals[i];
        }
    }
    __syncthreads();
    return value;
}

__global__ void select_index_blocks_bf16(const unsigned short *scores, const int64_t *positions,
                                         int *ids, int *error, int blocks, int topk, int base) {
    const int lane = threadIdx.x;
    const int visible = static_cast<int>((positions[blockIdx.x] + 1) / 4);
    ids += size_t(blockIdx.x) * topk;
    if (visible <= topk) {
        // Embedding reads all topk IDs, including padding on short rows.
        for (unsigned i = lane; i < topk; i += kIndexThreads) {
            ids[i] = i < visible ? base + i : 0;
        }
        return;
    }
    scores += size_t(blockIdx.x) * blocks;

    // Two MSB-first radix passes find the kth score. remaining is the
    // number of ties at that score to keep, in original block order.
    __shared__ int histogram[256];
    __shared__ int threshold, remaining;
    if (lane == 0) {
        threshold = 0;
        remaining = topk;
    }
    for (int shift = 8; shift >= 0; shift -= 8) {
        histogram[lane] = 0;
        __syncthreads();
        for (unsigned i = lane; i < visible; i += kIndexThreads) {
            const unsigned short bits = scores[i];
            if (shift == 8 && (bits & 0x7f80) == 0x7f80) {
                atomicExch(error, 1);
            }
            const unsigned key = index_key(bits);
            if (shift == 8 || (key & 0xff00) == threshold) {
                atomicAdd(&histogram[(key >> shift) & 255], 1);
            }
        }
        __syncthreads();
        const int bin = 255 - lane;
        const int rank = remaining;
        const int count = histogram[bin];
        const int above = index_prefix(count) - count;
        if (above < rank && rank <= above + count) {
            threshold |= bin << shift;
            remaining = rank - above;
        }
        __syncthreads();
    }

    // Each lane owns a contiguous interval. Scan the counts above and
    // equal to the threshold separately to avoid a second sort of IDs.
    const int begin = int(int64_t(visible) * lane / kIndexThreads);
    const int end = int(int64_t(visible) * (lane + 1) / kIndexThreads);
    int2 count = make_int2(0, 0);
    for (int i = begin; i < end; ++i) {
        const unsigned key = index_key(scores[i]);
        count.x += key > threshold;
        count.y += key == threshold;
    }
    count.x = index_prefix(count.x);
    count.y = index_prefix(count.y);
    int cursor = count.x + min(count.y, remaining);
    for (int i = end - 1; i >= begin; --i) {
        const unsigned key = index_key(scores[i]);
        if (key > threshold || (key == threshold && count.y-- <= remaining)) {
            ids[--cursor] = base + i;
        }
    }
}

} // namespace

extern "C" int dsv4_select_index_bf16(const void *scores, const int64_t *positions, int *ids, int *error,
                                      int rows, int blocks, int topk, int base, void *stream) {
    select_index_blocks_bf16<<<rows, kIndexThreads, 0, static_cast<cudaStream_t>(stream)>>>(
        static_cast<const unsigned short *>(scores), positions, ids, error, blocks, topk, base);
    return cudaGetLastError();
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

// --- Native ivcore11 TCU m16n16k16 Split-KV Multi-Token Direct-KV FlashMLA (Dim=512, Heads=16, BF16) ---
// Eliminates attn_pack & packed buffer allocation completely by reading SWA and compressed KV directly.
// Uses hardware __ivcorex_matrix_mad_f32x4_bf16x4 (ColMajor S: K as A, Q as B -> 2-shuffle softmax)
// and shares sK across kTokPerBlock (1/2/3) tokens from the same request with split-KV parallelism.
namespace {

using dsv4_v4bf16 = __bf16 __attribute__((ext_vector_type(4)));
using dsv4_v4f32 = float __attribute__((ext_vector_type(4)));

constexpr int kMlaTcuDim = 512;
constexpr int kMlaTcuDimPerWarp = 128;
constexpr int kMlaTcuDimTiles = 8;
constexpr int kMlaTcuTileRows = 32;
constexpr int kMlaTcuPadStride = kMlaTcuDim + 16; // 528 bf16 = 1056 B (64-bank conflict free)

template <int kHeads, int kPack, int kWarpGroups, bool WritePartial, bool InlineMeta>
__global__ void dsv4_flash_mla_tcu_bf16_kernel(
    __nv_bfloat16 *__restrict__ out_bf16,
    float *__restrict__ part_o,
    float *__restrict__ part_ml,
    const __nv_bfloat16 *__restrict__ query,
    const __nv_bfloat16 *__restrict__ swa,
    const __nv_bfloat16 *__restrict__ cmp,
    const float *__restrict__ sink,
    const int *__restrict__ meta,
    int4 in_swa_at,
    int4 in_swa_n,
    int4 in_cmp_at,
    int4 in_cmp_n,
    int tokens,
    int split_k,
    float scale) {
    constexpr int kTokPerBlock = kWarpGroups * kPack;
    const int split_id = static_cast<int>(blockIdx.x);
    const int tok_base = static_cast<int>(blockIdx.y) * kTokPerBlock;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp_all = tid >> 6;
    const int wg = warp_all >> 2;
    const int warp = warp_all & 3;
    const int lane = tid & 63;
    const int grp = lane >> 4;
    const int pos = lane & 15;
    const int sub_tok = (kPack == 2) ? (pos >> 3) : 0;
    const int head = (kPack == 2) ? (pos & 7) : pos;
    const int token = tok_base + wg * kPack + sub_tok;
    const bool lane_active = (token < tokens) && (head < kHeads);

    auto get_meta = [&](int tok, int &sa, int &sn, int &ca, int &cn) {
        if constexpr (InlineMeta) {
            sa = tok == 0 ? in_swa_at.x : (tok == 1 ? in_swa_at.y : (tok == 2 ? in_swa_at.z : in_swa_at.w));
            sn = tok == 0 ? in_swa_n.x : (tok == 1 ? in_swa_n.y : (tok == 2 ? in_swa_n.z : in_swa_n.w));
            ca = tok == 0 ? in_cmp_at.x : (tok == 1 ? in_cmp_at.y : (tok == 2 ? in_cmp_at.z : in_cmp_at.w));
            cn = tok == 0 ? in_cmp_n.x : (tok == 1 ? in_cmp_n.y : (tok == 2 ? in_cmp_n.z : in_cmp_n.w));
        } else {
            sa = meta[tok];
            sn = meta[tokens + tok];
            ca = meta[2 * tokens + tok];
            cn = meta[3 * tokens + tok];
        }
    };

    int u_swa_at = 0, u_swa_end = 0;
    int u_cmp_at = 0, u_cmp_end = 0;
    bool has_swa = false, has_cmp = false;
#pragma unroll
    for (int j = 0; j < kTokPerBlock; ++j) {
        if (tok_base + j < tokens) {
            int sa = 0, sn = 0, ca = 0, cn = 0;
            get_meta(tok_base + j, sa, sn, ca, cn);
            if (sn > 0) {
                if (!has_swa) {
                    u_swa_at = sa;
                    u_swa_end = sa + sn;
                    has_swa = true;
                } else {
                    if (sa < u_swa_at) {
                        u_swa_at = sa;
                    }
                    if (sa + sn > u_swa_end) {
                        u_swa_end = sa + sn;
                    }
                }
            }
            if (cmp != nullptr && cn > 0) {
                if (!has_cmp) {
                    u_cmp_at = ca;
                    u_cmp_end = ca + cn;
                    has_cmp = true;
                } else {
                    if (ca < u_cmp_at) {
                        u_cmp_at = ca;
                    }
                    if (ca + cn > u_cmp_end) {
                        u_cmp_end = ca + cn;
                    }
                }
            }
        }
    }
    const int u_swa_n = has_swa ? (u_swa_end - u_swa_at) : 0;
    const int u_cmp_n = has_cmp ? (u_cmp_end - u_cmp_at) : 0;
    const int total_len = u_swa_n + u_cmp_n;

    int my_sa = 0, my_sn = 0, my_ca = 0, my_cn = 0;
    if (lane_active) {
        get_meta(token, my_sa, my_sn, my_ca, my_cn);
    }
    const int my_swa_lo = my_sn > 0 ? (my_sa - u_swa_at) : 0;
    const int my_swa_hi = my_swa_lo + my_sn;
    const int my_cmp_lo = (cmp != nullptr && my_cn > 0) ? (u_swa_n + (my_ca - u_cmp_at)) : 0;
    const int my_cmp_hi = (cmp != nullptr && my_cn > 0) ? (my_cmp_lo + my_cn) : 0;

    const int tiles_total = (total_len + 15) >> 4;
    const int tiles_per = (tiles_total + split_k - 1) / split_k;
    const int kv_begin = split_id * tiles_per * 16;
    const int kv_end = min(total_len, (split_id + 1) * tiles_per * 16);

    if (kv_begin >= kv_end) {
        if constexpr (WritePartial) {
            if (lane_active && warp == 0 && grp == 0) {
                const long long ml_idx = ((static_cast<long long>(token) * split_k + split_id) * kHeads + head) * 2;
                part_ml[ml_idx] = -INFINITY;
                part_ml[ml_idx + 1] = 0.0f;
            }
        } else if (lane_active) {
            __nv_bfloat16 *o_head = out_bf16 + (static_cast<long long>(token) * kHeads + head) * kMlaTcuDim + warp * kMlaTcuDimPerWarp;
#pragma unroll
            for (int t = 0; t < kMlaTcuDimTiles; ++t) {
                __nv_bfloat16 *op = o_head + t * 16;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    op[grp + 4 * q] = __float2bfloat16(0.0f);
                }
            }
        }
        return;
    }

    const int k_off0 = grp * 2;
    const int k_off2 = grp * 2 + 8;
    const int d_warp = warp * kMlaTcuDimPerWarp;

    dsv4_v4bf16 q_frag[kMlaTcuDimTiles];
    dsv4_v4f32 o_acc[kMlaTcuDimTiles];
    if (lane_active) {
        const __nv_bfloat16 *q_head = query + (static_cast<long long>(token) * kHeads + head) * kMlaTcuDim + d_warp;
#pragma unroll
        for (int t = 0; t < kMlaTcuDimTiles; ++t) {
            const __nv_bfloat16 *qp = q_head + t * 16;
            uint32_t *qf = reinterpret_cast<uint32_t *>(&q_frag[t]);
            qf[0] = *reinterpret_cast<const uint32_t *>(qp + k_off0);
            qf[1] = *reinterpret_cast<const uint32_t *>(qp + k_off2);
            o_acc[t] = {0.f, 0.f, 0.f, 0.f};
        }
    } else {
#pragma unroll
        for (int t = 0; t < kMlaTcuDimTiles; ++t) {
            uint32_t *qf = reinterpret_cast<uint32_t *>(&q_frag[t]);
            qf[0] = 0u;
            qf[1] = 0u;
            o_acc[t] = {0.f, 0.f, 0.f, 0.f};
        }
    }

    __shared__ __nv_bfloat16 sK[kMlaTcuTileRows][kMlaTcuPadStride];
    __shared__ float sS[kWarpGroups][4][2 * 256];
    __shared__ __nv_bfloat16 sP[kWarpGroups][kMlaTcuTileRows][16];

    float local_m = -INFINITY;
    float local_l = 0.0f;

    const __nv_bfloat16 *swa_base = swa + static_cast<long long>(u_swa_at) * kMlaTcuDim;
    const __nv_bfloat16 *cmp_base = has_cmp ? (cmp + static_cast<long long>(u_cmp_at) * kMlaTcuDim) : nullptr;

    constexpr int kThreads = 256 * kWarpGroups;
    constexpr int kRowsPerPass = kThreads / 64;
    const int ld_col_u4 = tid & 63;
    const int ld_row0 = tid >> 6;

    for (int base = kv_begin; base < kv_end; base += kMlaTcuTileRows) {
        const int valid = min(kMlaTcuTileRows, kv_end - base);
        for (int r = ld_row0; r < kMlaTcuTileRows; r += kRowsPerPass) {
            const int idx = base + r;
            uint4 v = make_uint4(0, 0, 0, 0);
            if (r < valid) {
                const __nv_bfloat16 *src = (idx < u_swa_n)
                                             ? (swa_base + static_cast<long long>(idx) * kMlaTcuDim)
                                             : (cmp_base + static_cast<long long>(idx - u_swa_n) * kMlaTcuDim);
                v = *reinterpret_cast<const uint4 *>(src + ld_col_u4 * 8);
            }
            *reinterpret_cast<uint4 *>(&sK[r][ld_col_u4 * 8]) = v;
        }
        __syncthreads();

        {
            dsv4_v4f32 s0 = {0.f, 0.f, 0.f, 0.f};
            dsv4_v4f32 s1 = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
            for (int t = 0; t < kMlaTcuDimTiles; ++t) {
                const int d_col = d_warp + t * 16 + pos;
                dsv4_v4bf16 a0;
                a0[0] = *reinterpret_cast<const __bf16 *>(&sK[k_off0][d_col]);
                a0[1] = *reinterpret_cast<const __bf16 *>(&sK[k_off0 + 1][d_col]);
                a0[2] = *reinterpret_cast<const __bf16 *>(&sK[k_off2][d_col]);
                a0[3] = *reinterpret_cast<const __bf16 *>(&sK[k_off2 + 1][d_col]);
                s0 = __ivcorex_matrix_mad_f32x4_bf16x4(a0, q_frag[t], s0);
                if (valid > 16) {
                    dsv4_v4bf16 a1;
                    a1[0] = *reinterpret_cast<const __bf16 *>(&sK[16 + k_off0][d_col]);
                    a1[1] = *reinterpret_cast<const __bf16 *>(&sK[16 + k_off0 + 1][d_col]);
                    a1[2] = *reinterpret_cast<const __bf16 *>(&sK[16 + k_off2][d_col]);
                    a1[3] = *reinterpret_cast<const __bf16 *>(&sK[16 + k_off2 + 1][d_col]);
                    s1 = __ivcorex_matrix_mad_f32x4_bf16x4(a1, q_frag[t], s1);
                }
            }
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int slot = (grp + 4 * q) * 16 + pos;
                sS[wg][warp][slot] = s0[q];
                sS[wg][warp][256 + slot] = s1[q];
            }
        }
        __syncthreads();

        if (lane_active) {
            float sc0[4], sc1[4];
            float tile_m = -INFINITY;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const int kr = grp + 4 * q;
                const int slot = kr * 16 + pos;
                const int idx0 = base + kr;
                const bool v0 = (kr < valid) && ((idx0 >= my_swa_lo && idx0 < my_swa_hi) || (idx0 >= my_cmp_lo && idx0 < my_cmp_hi));
                const float sum0 = sS[wg][0][slot] + sS[wg][1][slot] + sS[wg][2][slot] + sS[wg][3][slot];
                sc0[q] = v0 ? (sum0 * scale) : -INFINITY;
                tile_m = fmaxf(tile_m, sc0[q]);

                const int idx1 = base + kr + 16;
                const bool v1 = (kr + 16 < valid) && ((idx1 >= my_swa_lo && idx1 < my_swa_hi) || (idx1 >= my_cmp_lo && idx1 < my_cmp_hi));
                const float sum1 = sS[wg][0][256 + slot] + sS[wg][1][256 + slot] + sS[wg][2][256 + slot] + sS[wg][3][256 + slot];
                sc1[q] = v1 ? (sum1 * scale) : -INFINITY;
                tile_m = fmaxf(tile_m, sc1[q]);
            }
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 16, 64));
            tile_m = fmaxf(tile_m, __shfl_xor_sync(0xffffffffu, tile_m, 32, 64));

            const float next_m = fmaxf(local_m, tile_m);
            const float alpha = (local_l > 0.0f && next_m > -INFINITY) ? __expf(local_m - next_m) : 0.0f;
            float p0[4], p1[4];
            float tile_l = 0.0f;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                p0[q] = (sc0[q] > -INFINITY) ? __expf(sc0[q] - next_m) : 0.0f;
                p1[q] = (sc1[q] > -INFINITY) ? __expf(sc1[q] - next_m) : 0.0f;
                tile_l += p0[q] + p1[q];
            }
            tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 16, 64);
            tile_l += __shfl_xor_sync(0xffffffffu, tile_l, 32, 64);
            local_l = local_l * alpha + tile_l;
            local_m = next_m;

#pragma unroll
            for (int t = 0; t < kMlaTcuDimTiles; ++t) {
                o_acc[t][0] *= alpha;
                o_acc[t][1] *= alpha;
                o_acc[t][2] *= alpha;
                o_acc[t][3] *= alpha;
            }
            if (warp == 0) {
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    sP[wg][grp + 4 * q][pos] = __float2bfloat16(p0[q]);
                    sP[wg][16 + grp + 4 * q][pos] = __float2bfloat16(p1[q]);
                }
            }
        } else if (warp == 0) {
            const __nv_bfloat16 zero_bf16 = __float2bfloat16(0.0f);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                sP[wg][grp + 4 * q][pos] = zero_bf16;
                sP[wg][16 + grp + 4 * q][pos] = zero_bf16;
            }
        }
        __syncthreads();

        {
            dsv4_v4bf16 bp0, bp1;
            bp0[0] = *reinterpret_cast<const __bf16 *>(&sP[wg][k_off0][pos]);
            bp0[1] = *reinterpret_cast<const __bf16 *>(&sP[wg][k_off0 + 1][pos]);
            bp0[2] = *reinterpret_cast<const __bf16 *>(&sP[wg][k_off2][pos]);
            bp0[3] = *reinterpret_cast<const __bf16 *>(&sP[wg][k_off2 + 1][pos]);
            if (valid > 16) {
                bp1[0] = *reinterpret_cast<const __bf16 *>(&sP[wg][16 + k_off0][pos]);
                bp1[1] = *reinterpret_cast<const __bf16 *>(&sP[wg][16 + k_off0 + 1][pos]);
                bp1[2] = *reinterpret_cast<const __bf16 *>(&sP[wg][16 + k_off2][pos]);
                bp1[3] = *reinterpret_cast<const __bf16 *>(&sP[wg][16 + k_off2 + 1][pos]);
            }
#pragma unroll
            for (int t = 0; t < kMlaTcuDimTiles; ++t) {
                const int d0 = d_warp + t * 16;
                dsv4_v4bf16 akt0;
                uint32_t *a0u = reinterpret_cast<uint32_t *>(&akt0);
                a0u[0] = *reinterpret_cast<const uint32_t *>(&sK[pos][d0 + k_off0]);
                a0u[1] = *reinterpret_cast<const uint32_t *>(&sK[pos][d0 + k_off2]);
                o_acc[t] = __ivcorex_matrix_mad_f32x4_bf16x4(akt0, bp0, o_acc[t]);
                if (valid > 16) {
                    dsv4_v4bf16 akt1;
                    uint32_t *a1u = reinterpret_cast<uint32_t *>(&akt1);
                    a1u[0] = *reinterpret_cast<const uint32_t *>(&sK[16 + pos][d0 + k_off0]);
                    a1u[1] = *reinterpret_cast<const uint32_t *>(&sK[16 + pos][d0 + k_off2]);
                    o_acc[t] = __ivcorex_matrix_mad_f32x4_bf16x4(akt1, bp1, o_acc[t]);
                }
            }
        }
        __syncthreads();
    }

    if (!lane_active) {
        return;
    }
    if constexpr (WritePartial) {
        if (warp == 0 && grp == 0) {
            const long long ml_idx = ((static_cast<long long>(token) * split_k + split_id) * kHeads + head) * 2;
            part_ml[ml_idx] = local_m;
            part_ml[ml_idx + 1] = local_l;
        }
        float *po = part_o + ((static_cast<long long>(token) * split_k + split_id) * kHeads + head) * kMlaTcuDim + d_warp;
#pragma unroll
        for (int t = 0; t < kMlaTcuDimTiles; ++t) {
            float *p = po + t * 16;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                p[grp + 4 * q] = o_acc[t][q];
            }
        }
    } else {
        const float sk = sink[head];
        const float gm = fmaxf(local_m, sk);
        const float c_o = local_l > 0.0f ? __expf(local_m - gm) : 0.0f;
        const float gl = local_l * c_o + __expf(sk - gm);
        const float mult = gl > 0.0f ? (c_o / gl) : 0.0f;
        __nv_bfloat16 *o_head = out_bf16 + (static_cast<long long>(token) * kHeads + head) * kMlaTcuDim + d_warp;
#pragma unroll
        for (int t = 0; t < kMlaTcuDimTiles; ++t) {
            __nv_bfloat16 *op = o_head + t * 16;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                op[grp + 4 * q] = __float2bfloat16(o_acc[t][q] * mult);
            }
        }
    }
}

__global__ void dsv4_flash_mla_tcu_merge_kernel(
    __nv_bfloat16 *__restrict__ out_bf16,
    const float *__restrict__ part_o,
    const float *__restrict__ part_ml,
    const float *__restrict__ sink,
    int tokens,
    int heads,
    int split_k) {
    const int head = static_cast<int>(blockIdx.x);
    const int token = static_cast<int>(blockIdx.y);
    const int d0 = static_cast<int>(threadIdx.x) * 8;
    float gm = sink[head];
    float ms[16], ls[16];
    for (int s = 0; s < split_k; ++s) {
        const long long idx = ((static_cast<long long>(token) * split_k + s) * heads + head) * 2;
        ms[s] = part_ml[idx];
        ls[s] = part_ml[idx + 1];
        if (ls[s] > 0.0f) {
            gm = fmaxf(gm, ms[s]);
        }
    }
    float gl = __expf(sink[head] - gm);
    float cs[16];
    for (int s = 0; s < split_k; ++s) {
        cs[s] = ls[s] > 0.0f ? __expf(ms[s] - gm) : 0.0f;
        gl += ls[s] * cs[s];
    }
    const float inv = gl > 0.0f ? (1.0f / gl) : 0.0f;
    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int s = 0; s < split_k; ++s) {
        const float c = cs[s];
        if (c > 0.0f) {
            const float *src = part_o + ((static_cast<long long>(token) * split_k + s) * heads + head) * kMlaTcuDim + d0;
            const float4 v0 = *reinterpret_cast<const float4 *>(src);
            const float4 v1 = *reinterpret_cast<const float4 *>(src + 4);
            acc[0] = fmaf(v0.x, c, acc[0]);
            acc[1] = fmaf(v0.y, c, acc[1]);
            acc[2] = fmaf(v0.z, c, acc[2]);
            acc[3] = fmaf(v0.w, c, acc[3]);
            acc[4] = fmaf(v1.x, c, acc[4]);
            acc[5] = fmaf(v1.y, c, acc[5]);
            acc[6] = fmaf(v1.z, c, acc[6]);
            acc[7] = fmaf(v1.w, c, acc[7]);
        }
    }
    uint4 out_raw;
    __nv_bfloat162 *op = reinterpret_cast<__nv_bfloat162 *>(&out_raw);
    op[0] = __floats2bfloat162_rn(acc[0] * inv, acc[1] * inv);
    op[1] = __floats2bfloat162_rn(acc[2] * inv, acc[3] * inv);
    op[2] = __floats2bfloat162_rn(acc[4] * inv, acc[5] * inv);
    op[3] = __floats2bfloat162_rn(acc[6] * inv, acc[7] * inv);
    *reinterpret_cast<uint4 *>(out_bf16 + (static_cast<long long>(token) * heads + head) * kMlaTcuDim + d0) = out_raw;
}

struct MlaTcuScratch {
    int device = -1;
    float *part_o = nullptr;
    float *part_ml = nullptr;
    size_t cap_head_slots = 0; // tokens * split_k * heads
    bool ensure(size_t need_head_slots) {
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            return false;
        }
        if (device != dev) {
            if (part_o) {
                cudaFree(part_o);
            }
            if (part_ml) {
                cudaFree(part_ml);
            }
            part_o = nullptr;
            part_ml = nullptr;
            cap_head_slots = 0;
            device = dev;
        }
        if (need_head_slots <= cap_head_slots) {
            return true;
        }
        if (part_o) {
            cudaFree(part_o);
        }
        if (part_ml) {
            cudaFree(part_ml);
        }
        part_o = nullptr;
        part_ml = nullptr;
        cap_head_slots = 0;
        const size_t alloc = need_head_slots < 1024 ? 1024 : need_head_slots;
        if (cudaMalloc(&part_o, alloc * kMlaTcuDim * sizeof(float)) != cudaSuccess
            || cudaMalloc(&part_ml, alloc * 2 * sizeof(float)) != cudaSuccess) {
            if (part_o) {
                cudaFree(part_o);
            }
            if (part_ml) {
                cudaFree(part_ml);
            }
            part_o = nullptr;
            part_ml = nullptr;
            return false;
        }
        cap_head_slots = alloc;
        return true;
    }
};

} // namespace

extern "C" int dsv4_flash_mla_tcu_bf16(void *out,
                                       const void *query,
                                       const void *swa,
                                       const void *cmp,
                                       const void *sink,
                                       const void *meta,
                                       int tokens,
                                       int heads,
                                       int dim,
                                       int tok_group,
                                       int max_kv_len,
                                       float scale,
                                       void *stream) {
    if (tokens <= 0 || tokens > 65535 || (heads != 8 && heads != 16) || dim != 512 || meta == nullptr) {
        return -1;
    }
    const int max_tiles = (max_kv_len + 15) >> 4;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    const int4 z = make_int4(0, 0, 0, 0);
    auto *o_p = static_cast<__nv_bfloat16 *>(out);
    const auto *q_p = static_cast<const __nv_bfloat16 *>(query);
    const auto *swa_p = static_cast<const __nv_bfloat16 *>(swa);
    const auto *cmp_p = static_cast<const __nv_bfloat16 *>(cmp);
    const auto *sink_p = static_cast<const float *>(sink);
    const auto *meta_p = static_cast<const int *>(meta);

    int kpack = 1;
    int kwg = 1;
    if (heads == 8) {
        if ((tok_group % 6) == 0 && (tokens % 6) == 0 && tokens <= 48) {
            kpack = 2;
            kwg = 3; // 6 tokens/block (verify B=4x6 -> 4 groups, 100% N=16 TCU!)
        } else if ((tok_group % 2) == 0 && (tokens % 2) == 0) {
            kpack = 2;
            kwg = 1; // 2 tokens/block (prefill / even batch, 100% N=16 TCU!)
        } else {
            kpack = 1;
            kwg = 1;
        }
    } else {
        kpack = 1;
        kwg = ((tok_group % 3) == 0 && (tokens % 3) == 0) ? 3
                                                          : (((tok_group % 2) == 0 && (tokens % 2) == 0) ? 2 : 1);
    }
    const int ktp = kpack * kwg;
    const int n_groups = tokens / ktp;

    // Target >= 16 blocks across the 16 CUs on BI-V150 while keeping >= 2 tiles/split.
    int split_k = 1;
    if (n_groups <= 2) {
        split_k = 8;
    } else if (n_groups <= 4) {
        split_k = 4;
    } else if (n_groups <= 8) {
        split_k = 2;
    } else if (n_groups <= 16 && max_tiles >= 16) {
        split_k = 2;
    }
    const int max_useful = max_tiles >= 2 ? (max_tiles >> 1) : 1;
    if (split_k > max_useful) {
        split_k = max_useful;
    }
    if (split_k < 1) {
        split_k = 1;
    }
    if (split_k > 16) {
        split_k = 16;
    }

    float *po = nullptr;
    float *pml = nullptr;
    if (split_k > 1) {
        static thread_local MlaTcuScratch scratch;
        if (!scratch.ensure(static_cast<size_t>(tokens) * static_cast<size_t>(split_k) * static_cast<size_t>(heads))) {
            return -1;
        }
        po = scratch.part_o;
        pml = scratch.part_ml;
    }

    if (heads == 8) {
        if (split_k == 1) {
            if (kpack == 2 && kwg == 3) {
                dsv4_flash_mla_tcu_bf16_kernel<8, 2, 3, false, false><<<dim3(1, n_groups), 768, 0, s>>>(
                    o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, 1, scale);
            } else if (kpack == 2 && kwg == 1) {
                dsv4_flash_mla_tcu_bf16_kernel<8, 2, 1, false, false><<<dim3(1, n_groups), 256, 0, s>>>(
                    o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, 1, scale);
            } else {
                dsv4_flash_mla_tcu_bf16_kernel<8, 1, 1, false, false><<<dim3(1, n_groups), 256, 0, s>>>(
                    o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, 1, scale);
            }
        } else {
            if (kpack == 2 && kwg == 3) {
                dsv4_flash_mla_tcu_bf16_kernel<8, 2, 3, true, false><<<dim3(split_k, n_groups), 768, 0, s>>>(
                    o_p, po, pml, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, split_k, scale);
            } else if (kpack == 2 && kwg == 1) {
                dsv4_flash_mla_tcu_bf16_kernel<8, 2, 1, true, false><<<dim3(split_k, n_groups), 256, 0, s>>>(
                    o_p, po, pml, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, split_k, scale);
            } else {
                dsv4_flash_mla_tcu_bf16_kernel<8, 1, 1, true, false><<<dim3(split_k, n_groups), 256, 0, s>>>(
                    o_p, po, pml, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, split_k, scale);
            }
            dsv4_flash_mla_tcu_merge_kernel<<<dim3(8, tokens), 64, 0, s>>>(
                o_p, po, pml, sink_p, tokens, 8, split_k);
        }
    } else {
        if (split_k == 1) {
            if (kwg == 3) {
                dsv4_flash_mla_tcu_bf16_kernel<16, 1, 3, false, false><<<dim3(1, n_groups), 768, 0, s>>>(
                    o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, 1, scale);
            } else if (kwg == 2) {
                dsv4_flash_mla_tcu_bf16_kernel<16, 1, 2, false, false><<<dim3(1, n_groups), 512, 0, s>>>(
                    o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, 1, scale);
            } else {
                dsv4_flash_mla_tcu_bf16_kernel<16, 1, 1, false, false><<<dim3(1, n_groups), 256, 0, s>>>(
                    o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, 1, scale);
            }
        } else {
            if (kwg == 3) {
                dsv4_flash_mla_tcu_bf16_kernel<16, 1, 3, true, false><<<dim3(split_k, n_groups), 768, 0, s>>>(
                    o_p, po, pml, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, split_k, scale);
            } else if (kwg == 2) {
                dsv4_flash_mla_tcu_bf16_kernel<16, 1, 2, true, false><<<dim3(split_k, n_groups), 512, 0, s>>>(
                    o_p, po, pml, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, split_k, scale);
            } else {
                dsv4_flash_mla_tcu_bf16_kernel<16, 1, 1, true, false><<<dim3(split_k, n_groups), 256, 0, s>>>(
                    o_p, po, pml, q_p, swa_p, cmp_p, sink_p, meta_p, z, z, z, z, tokens, split_k, scale);
            }
            dsv4_flash_mla_tcu_merge_kernel<<<dim3(16, tokens), 64, 0, s>>>(
                o_p, po, pml, sink_p, tokens, 16, split_k);
        }
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_flash_mla_tcu_inline_bf16(void *out,
                                              const void *query,
                                              const void *swa,
                                              const void *cmp,
                                              const void *sink,
                                              int swa_at0, int swa_at1, int swa_at2, int swa_at3,
                                              int swa_n0, int swa_n1, int swa_n2, int swa_n3,
                                              int cmp_at0, int cmp_at1, int cmp_at2, int cmp_at3,
                                              int cmp_n0, int cmp_n1, int cmp_n2, int cmp_n3,
                                              int tokens,
                                              int heads,
                                              int dim,
                                              int max_kv_len,
                                              float scale,
                                              void *stream) {
    if (tokens <= 0 || tokens > 4 || (heads != 8 && heads != 16) || dim != 512) {
        return -1;
    }
    const int max_tiles = (max_kv_len + 15) >> 4;
    const int max_useful = max_tiles >= 2 ? (max_tiles >> 1) : 1;
    // Match the single-query reduction when a short chunk crosses the
    // sparse index threshold. Different splits can change BF16 routing.
    int split_k = 8;
    if (split_k > max_useful) {
        split_k = max_useful;
    }
    if (split_k < 1) {
        split_k = 1;
    }
    if (split_k > 16) {
        split_k = 16;
    }

    auto s = reinterpret_cast<cudaStream_t>(stream);
    const int4 sa = make_int4(swa_at0, swa_at1, swa_at2, swa_at3);
    const int4 sn = make_int4(swa_n0, swa_n1, swa_n2, swa_n3);
    const int4 ca = make_int4(cmp_at0, cmp_at1, cmp_at2, cmp_at3);
    const int4 cn = make_int4(cmp_n0, cmp_n1, cmp_n2, cmp_n3);

    auto *o_p = static_cast<__nv_bfloat16 *>(out);
    const auto *q_p = static_cast<const __nv_bfloat16 *>(query);
    const auto *swa_p = static_cast<const __nv_bfloat16 *>(swa);
    const auto *cmp_p = static_cast<const __nv_bfloat16 *>(cmp);
    const auto *sink_p = static_cast<const float *>(sink);

    if (split_k <= 1) {
        if (heads == 8) {
            dsv4_flash_mla_tcu_bf16_kernel<8, 1, 1, false, true><<<dim3(1, tokens), 256, 0, s>>>(
                o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, nullptr, sa, sn, ca, cn, tokens, 1, scale);
        } else {
            dsv4_flash_mla_tcu_bf16_kernel<16, 1, 1, false, true><<<dim3(1, tokens), 256, 0, s>>>(
                o_p, nullptr, nullptr, q_p, swa_p, cmp_p, sink_p, nullptr, sa, sn, ca, cn, tokens, 1, scale);
        }
    } else {
        static thread_local MlaTcuScratch scratch;
        if (!scratch.ensure(static_cast<size_t>(tokens) * static_cast<size_t>(split_k) * static_cast<size_t>(heads))) {
            return -1;
        }
        if (heads == 8) {
            dsv4_flash_mla_tcu_bf16_kernel<8, 1, 1, true, true><<<dim3(split_k, tokens), 256, 0, s>>>(
                o_p, scratch.part_o, scratch.part_ml, q_p, swa_p, cmp_p, sink_p, nullptr, sa, sn, ca, cn, tokens, split_k, scale);
        } else {
            dsv4_flash_mla_tcu_bf16_kernel<16, 1, 1, true, true><<<dim3(split_k, tokens), 256, 0, s>>>(
                o_p, scratch.part_o, scratch.part_ml, q_p, swa_p, cmp_p, sink_p, nullptr, sa, sn, ca, cn, tokens, split_k, scale);
        }
        dsv4_flash_mla_tcu_merge_kernel<<<dim3(heads, tokens), 64, 0, s>>>(
            o_p, scratch.part_o, scratch.part_ml, sink_p, tokens, heads, split_k);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

// ============================================================================
// Metric 2: Optimized MoE Sparse Routing Primitives for ivcore11 (warp=64)
//   1. dsv4_moe_route_f32_v2         : Fused 1-kernel small-T router + 64-lane
//                                      warp TopK + parallel ballot emit (zero
//                                      <<<1,1>>>, zero mix alloc/memset)
//   2. dsv4_moe_align_ids            : Standalone warp-coalesced dispatch index
//                                      (1:1 peer of ixformer::moe_compute_token_index)
//   3. dsv4_moe_gather_bf16          : 128-bit uint4 coalesced BF16 dispatch gather
//   4. dsv4_moe_gather_quant_i8_bf16 : Fused uint4 gather + per-channel INT8 quant
//   5. dsv4_moe_scatter_add_v2_bf16  : O(topk) 128-bit uint4 BF16 token combine
// ============================================================================

namespace {

__device__ __forceinline__ float softplus_sqrt_fast(float v) {
    const float sp = v > 20.0f ? v : (v < -20.0f ? __expf(v) : __logf(1.0f + __expf(v)));
    return sqrtf(fmaxf(sp, 0.0f));
}

// Ultra-fast specialized single-block fused router for DeepSeek-V4 decode (T <= 16, E == 256, topk == 6, !hash, mix == nullptr).
// Zero hash branch, #pragma unroll topk=6, warp-parallel normalize & parallel stable emit -> ~9.8 us!
__global__ void router_fused_fast_topk6_kernel(const float *__restrict__ logits,
                                               const float *__restrict__ bias,
                                               int tokens,
                                               int tp_size,
                                               int tp_rank,
                                               int renormalize,
                                               float routed_scale,
                                               int local_experts,
                                               int *__restrict__ counts,
                                               int *__restrict__ row_token,
                                               float *__restrict__ row_weight,
                                               int *__restrict__ tok_slot,
                                               float *__restrict__ tok_weight) {
    __shared__ int sh_counts[32];
    __shared__ int sh_offset[32];
    __shared__ int sh_local_e[96];
    __shared__ float sh_w[96];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        sh_counts[tid] = 0;
    }
    __syncthreads();

    const int t = tid >> 6;
    const int lane = tid & 63;
    const float *row = logits + static_cast<long long>(t) * 256;
    const float r0 = softplus_sqrt_fast(row[lane]);
    const float r1 = softplus_sqrt_fast(row[lane + 64]);
    const float r2 = softplus_sqrt_fast(row[lane + 128]);
    const float r3 = softplus_sqrt_fast(row[lane + 192]);
    float s0 = r0 + (bias != nullptr ? bias[lane] : 0.0f);
    float s1 = r1 + (bias != nullptr ? bias[lane + 64] : 0.0f);
    float s2 = r2 + (bias != nullptr ? bias[lane + 128] : 0.0f);
    float s3 = r3 + (bias != nullptr ? bias[lane + 192] : 0.0f);

    float denom = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float bv = s0;
        int bi = lane;
        if (s1 > bv) {
            bv = s1;
            bi = lane + 64;
        }
        if (s2 > bv) {
            bv = s2;
            bi = lane + 128;
        }
        if (s3 > bv) {
            bv = s3;
            bi = lane + 192;
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 64);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_r = 0.0f;
        if ((bi & 63) == lane) {
            const int wj = bi >> 6;
            if (wj == 0) {
                win_r = r0;
                s0 = -CUDART_INF_F;
            } else if (wj == 1) {
                win_r = r1;
                s1 = -CUDART_INF_F;
            } else if (wj == 2) {
                win_r = r2;
                s2 = -CUDART_INF_F;
            } else {
                win_r = r3;
                s3 = -CUDART_INF_F;
            }
        }
        win_r = __shfl_sync(0xffffffffu, win_r, bi & 63, 64);
        if (lane == 0) {
            sh_local_e[t * 6 + k] = bi;
            sh_w[t * 6 + k] = win_r;
            denom += win_r;
        }
    }

    denom = __shfl_sync(0xffffffffu, denom, 0, 64);
    if (lane < 6) {
        const float mul = (renormalize && denom != 0.0f) ? (routed_scale / denom) : routed_scale;
        const int idx = t * 6 + lane;
        const int id = sh_local_e[idx];
        const float w = sh_w[idx] * mul;
        if ((id % tp_size) == tp_rank) {
            const int le = id / tp_size;
            sh_local_e[idx] = le;
            sh_w[idx] = w;
            atomicAdd(&sh_counts[le], 1);
        } else {
            sh_local_e[idx] = -1;
            sh_w[idx] = 0.0f;
            tok_slot[idx] = -1;
            tok_weight[idx] = 0.0f;
        }
    }
    __syncthreads();

    if (tid < 64) {
        const int c = (tid < local_experts) ? sh_counts[tid] : 0;
        if (tid < local_experts) {
            counts[tid] = c;
        }
        int inc = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, inc, off, 64);
            if (tid >= off) {
                inc += prev;
            }
        }
        if (tid < local_experts) {
            sh_offset[tid] = inc - c;
        }
    }
    __syncthreads();

    const int n_routes = tokens * 6;
    if (tid < n_routes) {
        const int le = sh_local_e[tid];
        if (le >= 0) {
            int rank = 0;
            for (int j = 0; j < tid; ++j) {
                if (sh_local_e[j] == le) {
                    ++rank;
                }
            }
            const int slot = sh_offset[le] + rank;
            const float w = sh_w[tid];
            row_token[slot] = tid / 6;
            row_weight[slot] = w;
            tok_slot[tid] = slot;
            tok_weight[tid] = w;
        }
    }
}

// Fast specialized warp-64 TopK for E == 256, topk == 6, !hash (verify T=24 & prefill T=1024).
__global__ void router_topk_warp64_topk6_kernel(const float *__restrict__ logits,
                                                const float *__restrict__ bias,
                                                int tokens,
                                                int tp_size,
                                                int tp_rank,
                                                int renormalize,
                                                float routed_scale,
                                                int *__restrict__ chosen_local_e,
                                                float *__restrict__ chosen_w,
                                                int *__restrict__ tok_slot,
                                                float *__restrict__ tok_weight,
                                                int *__restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= tokens) {
        return;
    }
    __shared__ int sh_id[6];
    __shared__ float sh_raw[6];
    const float *row = logits + static_cast<long long>(t) * 256;
    const float r0 = softplus_sqrt_fast(row[lane]);
    const float r1 = softplus_sqrt_fast(row[lane + 64]);
    const float r2 = softplus_sqrt_fast(row[lane + 128]);
    const float r3 = softplus_sqrt_fast(row[lane + 192]);
    float s0 = r0 + (bias != nullptr ? bias[lane] : 0.0f);
    float s1 = r1 + (bias != nullptr ? bias[lane + 64] : 0.0f);
    float s2 = r2 + (bias != nullptr ? bias[lane + 128] : 0.0f);
    float s3 = r3 + (bias != nullptr ? bias[lane + 192] : 0.0f);

    float denom = 0.0f;
#pragma unroll
    for (int k = 0; k < 6; ++k) {
        float bv = s0;
        int bi = lane;
        if (s1 > bv) {
            bv = s1;
            bi = lane + 64;
        }
        if (s2 > bv) {
            bv = s2;
            bi = lane + 128;
        }
        if (s3 > bv) {
            bv = s3;
            bi = lane + 192;
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, off, 64);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, off, 64);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        float win_r = 0.0f;
        if ((bi & 63) == lane) {
            const int wj = bi >> 6;
            if (wj == 0) {
                win_r = r0;
                s0 = -CUDART_INF_F;
            } else if (wj == 1) {
                win_r = r1;
                s1 = -CUDART_INF_F;
            } else if (wj == 2) {
                win_r = r2;
                s2 = -CUDART_INF_F;
            } else {
                win_r = r3;
                s3 = -CUDART_INF_F;
            }
        }
        win_r = __shfl_sync(0xffffffffu, win_r, bi & 63, 64);
        if (lane == 0) {
            sh_id[k] = bi;
            sh_raw[k] = win_r;
            denom += win_r;
        }
    }

    denom = __shfl_sync(0xffffffffu, denom, 0, 64);
    if (lane < 6) {
        const float mul = (renormalize && denom != 0.0f) ? (routed_scale / denom) : routed_scale;
        const int idx = t * 6 + lane;
        const int id = sh_id[lane];
        const float w = sh_raw[lane] * mul;
        if ((id % tp_size) == tp_rank) {
            const int le = id / tp_size;
            chosen_local_e[idx] = le;
            chosen_w[idx] = w;
            atomicAdd(counts + le, 1);
        } else {
            chosen_local_e[idx] = -1;
            chosen_w[idx] = 0.0f;
            tok_slot[idx] = -1;
            tok_weight[idx] = 0.0f;
        }
    }
}

// Path A: Single-block fused router for small batches (T <= 16, E <= 256, local_E <= 32).
// Replaces 2x cudaMemset + router_topk_kernel + router_emit_kernel<<<1,1>>> with 1 launch.
__global__ void router_fused_small_kernel(const float *__restrict__ logits,
                                          const float *__restrict__ bias,
                                          const long long *__restrict__ tid2eid,
                                          const long long *__restrict__ token_ids,
                                          int tokens,
                                          int n_experts,
                                          int topk,
                                          int tp_size,
                                          int tp_rank,
                                          int hash_mode,
                                          int renormalize,
                                          float routed_scale,
                                          int local_experts,
                                          int *__restrict__ counts,
                                          int *__restrict__ row_token,
                                          float *__restrict__ row_weight,
                                          int *__restrict__ tok_slot,
                                          float *__restrict__ tok_weight) {
    __shared__ int sh_counts[32];
    __shared__ int sh_offset[32];
    __shared__ int sh_local_e[16 * kRouterMaxTopK];
    __shared__ float sh_w[16 * kRouterMaxTopK];

    const int tid = static_cast<int>(threadIdx.x);
    if (tid < 32) {
        sh_counts[tid] = 0;
    }
    __syncthreads();

    const int t = tid >> 6;
    const int lane = tid & 63;

    if (t < tokens) {
        const float *row = logits + static_cast<long long>(t) * n_experts;
        if (hash_mode) {
            if (lane < topk) {
                const long long tok_id = token_ids[t];
                const int id = static_cast<int>(tid2eid[tok_id * topk + lane]);
                const float r = softplus_sqrt(row[id]);
                sh_local_e[t * topk + lane] = id;
                sh_w[t * topk + lane] = r;
            }
            __syncwarp();
            if (lane == 0) {
                float denom = 0.0f;
                for (int k = 0; k < topk; ++k) {
                    denom += sh_w[t * topk + k];
                }
                const float mul = (renormalize && denom != 0.0f) ? (routed_scale / denom) : routed_scale;
                for (int k = 0; k < topk; ++k) {
                    const int idx = t * topk + k;
                    const int id = sh_local_e[idx];
                    const float w = sh_w[idx] * mul;
                    if (id < n_experts && (id % tp_size) == tp_rank) {
                        const int le = id / tp_size;
                        sh_local_e[idx] = le;
                        sh_w[idx] = w;
                        atomicAdd(&sh_counts[le], 1);
                    } else {
                        sh_local_e[idx] = -1;
                        sh_w[idx] = 0.0f;
                        tok_slot[idx] = -1;
                        tok_weight[idx] = 0.0f;
                    }
                }
            }
        } else {
            float s0 = -CUDART_INF_F, s1 = -CUDART_INF_F, s2 = -CUDART_INF_F, s3 = -CUDART_INF_F;
            float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
            const int e0 = lane;
            const int e1 = lane + 64;
            const int e2 = lane + 128;
            const int e3 = lane + 192;
            if (e0 < n_experts) {
                r0 = softplus_sqrt(row[e0]);
                s0 = r0 + (bias != nullptr ? bias[e0] : 0.0f);
            }
            if (e1 < n_experts) {
                r1 = softplus_sqrt(row[e1]);
                s1 = r1 + (bias != nullptr ? bias[e1] : 0.0f);
            }
            if (e2 < n_experts) {
                r2 = softplus_sqrt(row[e2]);
                s2 = r2 + (bias != nullptr ? bias[e2] : 0.0f);
            }
            if (e3 < n_experts) {
                r3 = softplus_sqrt(row[e3]);
                s3 = r3 + (bias != nullptr ? bias[e3] : 0.0f);
            }

            // Store chosen ids/raw directly in shared mem (zero local-memory spill!).
            float denom = 0.0f;
            for (int k = 0; k < topk; ++k) {
                float best_v = s0;
                int best_i = (e0 < n_experts) ? e0 : n_experts;
                if (e1 < n_experts && s1 > best_v) {
                    best_v = s1;
                    best_i = e1;
                }
                if (e2 < n_experts && s2 > best_v) {
                    best_v = s2;
                    best_i = e2;
                }
                if (e3 < n_experts && s3 > best_v) {
                    best_v = s3;
                    best_i = e3;
                }
#pragma unroll
                for (int off = 32; off > 0; off >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 64);
                    const int oi = __shfl_xor_sync(0xffffffffu, best_i, off, 64);
                    if (ov > best_v || (ov == best_v && oi < best_i)) {
                        best_v = ov;
                        best_i = oi;
                    }
                }
                float win_r = 0.0f;
                if (best_i < n_experts && (best_i & 63) == lane) {
                    const int wj = best_i >> 6;
                    if (wj == 0) {
                        win_r = r0;
                        s0 = -CUDART_INF_F;
                    } else if (wj == 1) {
                        win_r = r1;
                        s1 = -CUDART_INF_F;
                    } else if (wj == 2) {
                        win_r = r2;
                        s2 = -CUDART_INF_F;
                    } else {
                        win_r = r3;
                        s3 = -CUDART_INF_F;
                    }
                }
                win_r = __shfl_sync(0xffffffffu, win_r, best_i & 63, 64);
                if (lane == 0) {
                    const int idx = t * topk + k;
                    sh_local_e[idx] = best_i;
                    sh_w[idx] = win_r;
                    denom += win_r;
                }
            }
            if (lane == 0) {
                const float mul = (renormalize && denom != 0.0f) ? (routed_scale / denom) : routed_scale;
                for (int k = 0; k < topk; ++k) {
                    const int idx = t * topk + k;
                    const int id = sh_local_e[idx];
                    const float w = sh_w[idx] * mul;
                    if (id < n_experts && (id % tp_size) == tp_rank) {
                        const int le = id / tp_size;
                        sh_local_e[idx] = le;
                        sh_w[idx] = w;
                        atomicAdd(&sh_counts[le], 1);
                    } else {
                        sh_local_e[idx] = -1;
                        sh_w[idx] = 0.0f;
                        tok_slot[idx] = -1;
                        tok_weight[idx] = 0.0f;
                    }
                }
            }
        }
    }
    __syncthreads();

    // Warp 0: write counts, warp-parallel prefix sum (5 steps), and emit all local_experts in parallel.
    if (tid < 64) {
        const int c = (tid < local_experts) ? sh_counts[tid] : 0;
        if (tid < local_experts) {
            counts[tid] = c;
        }
        // Exclusive prefix sum across 32 lanes via 5-step __shfl_up_sync.
        int inc = c;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int prev = __shfl_up_sync(0xffffffffu, inc, off, 64);
            if (tid >= off) {
                inc += prev;
            }
        }
        const int excl = inc - c;
        if (tid < local_experts && c > 0) {
            int cursor = excl;
            const int end_slot = cursor + c;
            const int n_routes = tokens * topk;
            for (int idx = 0; idx < n_routes && cursor < end_slot; ++idx) {
                if (sh_local_e[idx] == tid) {
                    const float w = sh_w[idx];
                    row_token[cursor] = idx / topk;
                    row_weight[cursor] = w;
                    tok_slot[idx] = cursor;
                    tok_weight[idx] = w;
                    ++cursor;
                }
            }
        }
    }
}

// Path B Pass 1: 1 warp (64 threads) per token TopK + normalize + scale (zero local-memory spill!).
__global__ void router_topk_warp64_kernel(const float *__restrict__ logits,
                                          const float *__restrict__ bias,
                                          const long long *__restrict__ tid2eid,
                                          const long long *__restrict__ token_ids,
                                          int tokens,
                                          int n_experts,
                                          int topk,
                                          int hash_mode,
                                          int tp_size,
                                          int tp_rank,
                                          int renormalize,
                                          float routed_scale,
                                          int *__restrict__ chosen_local_e,
                                          float *__restrict__ chosen_w,
                                          int *__restrict__ tok_slot,
                                          float *__restrict__ tok_weight,
                                          int *__restrict__ counts) {
    const int t = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (t >= tokens) {
        return;
    }
    __shared__ int sh_id[kRouterMaxTopK];
    __shared__ float sh_raw[kRouterMaxTopK];
    const float *row = logits + static_cast<long long>(t) * n_experts;

    if (hash_mode) {
        if (lane < topk) {
            const long long tok_id = token_ids[t];
            const int id = static_cast<int>(tid2eid[tok_id * topk + lane]);
            sh_id[lane] = id;
            sh_raw[lane] = softplus_sqrt(row[id]);
        }
        __syncwarp();
        if (lane == 0) {
            float denom = 0.0f;
            for (int k = 0; k < topk; ++k) {
                denom += sh_raw[k];
            }
            const float mul = (renormalize && denom != 0.0f) ? (routed_scale / denom) : routed_scale;
            for (int k = 0; k < topk; ++k) {
                const int id = sh_id[k];
                const float w = sh_raw[k] * mul;
                const int idx = t * topk + k;
                if (id < n_experts && (id % tp_size) == tp_rank) {
                    const int le = id / tp_size;
                    chosen_local_e[idx] = le;
                    chosen_w[idx] = w;
                    atomicAdd(counts + le, 1);
                } else {
                    chosen_local_e[idx] = -1;
                    chosen_w[idx] = 0.0f;
                    tok_slot[idx] = -1;
                    tok_weight[idx] = 0.0f;
                }
            }
        }
        return;
    }

    float s0 = -CUDART_INF_F, s1 = -CUDART_INF_F, s2 = -CUDART_INF_F, s3 = -CUDART_INF_F;
    float r0 = 0.0f, r1 = 0.0f, r2 = 0.0f, r3 = 0.0f;
    const int e0 = lane;
    const int e1 = lane + 64;
    const int e2 = lane + 128;
    const int e3 = lane + 192;
    if (e0 < n_experts) {
        r0 = softplus_sqrt(row[e0]);
        s0 = r0 + (bias != nullptr ? bias[e0] : 0.0f);
    }
    if (e1 < n_experts) {
        r1 = softplus_sqrt(row[e1]);
        s1 = r1 + (bias != nullptr ? bias[e1] : 0.0f);
    }
    if (e2 < n_experts) {
        r2 = softplus_sqrt(row[e2]);
        s2 = r2 + (bias != nullptr ? bias[e2] : 0.0f);
    }
    if (e3 < n_experts) {
        r3 = softplus_sqrt(row[e3]);
        s3 = r3 + (bias != nullptr ? bias[e3] : 0.0f);
    }

    float denom = 0.0f;
    for (int k = 0; k < topk; ++k) {
        float best_v = s0;
        int best_i = (e0 < n_experts) ? e0 : n_experts;
        if (e1 < n_experts && s1 > best_v) {
            best_v = s1;
            best_i = e1;
        }
        if (e2 < n_experts && s2 > best_v) {
            best_v = s2;
            best_i = e2;
        }
        if (e3 < n_experts && s3 > best_v) {
            best_v = s3;
            best_i = e3;
        }
#pragma unroll
        for (int off = 32; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, best_v, off, 64);
            const int oi = __shfl_xor_sync(0xffffffffu, best_i, off, 64);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        float win_r = 0.0f;
        if (best_i < n_experts && (best_i & 63) == lane) {
            const int wj = best_i >> 6;
            if (wj == 0) {
                win_r = r0;
                s0 = -CUDART_INF_F;
            } else if (wj == 1) {
                win_r = r1;
                s1 = -CUDART_INF_F;
            } else if (wj == 2) {
                win_r = r2;
                s2 = -CUDART_INF_F;
            } else {
                win_r = r3;
                s3 = -CUDART_INF_F;
            }
        }
        win_r = __shfl_sync(0xffffffffu, win_r, best_i & 63, 64);
        if (lane == 0) {
            sh_id[k] = best_i;
            sh_raw[k] = win_r;
            denom += win_r;
        }
    }

    if (lane == 0) {
        const float mul = (renormalize && denom != 0.0f) ? (routed_scale / denom) : routed_scale;
        for (int k = 0; k < topk; ++k) {
            const int id = sh_id[k];
            const float w = sh_raw[k] * mul;
            const int idx = t * topk + k;
            if (id < n_experts && (id % tp_size) == tp_rank) {
                const int le = id / tp_size;
                chosen_local_e[idx] = le;
                chosen_w[idx] = w;
                atomicAdd(counts + le, 1);
            } else {
                chosen_local_e[idx] = -1;
                chosen_w[idx] = 0.0f;
                tok_slot[idx] = -1;
                tok_weight[idx] = 0.0f;
            }
        }
    }
}

// Path B Pass 2: 1 warp (64 threads) per local expert using 64-bit __ballot_sync.
// Preserves exact (t, k) stable order with zero atomics and early-exit on sparse experts.
__global__ void router_emit_parallel_kernel(const int *__restrict__ chosen_local_e,
                                            const float *__restrict__ chosen_w,
                                            const int *__restrict__ counts,
                                            int tokens,
                                            int topk,
                                            int local_experts,
                                            int rows_cap,
                                            int *__restrict__ row_token,
                                            float *__restrict__ row_weight,
                                            int *__restrict__ tok_slot,
                                            float *__restrict__ tok_weight,
                                            float *__restrict__ mix) {
    const int e = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (e >= local_experts) {
        return;
    }

    // Compute prefix sum base = sum_{j < e} counts[j] and total = sum_j counts[j].
    const int c_lane = (lane < local_experts) ? counts[lane] : 0;
    int base = (lane < e) ? c_lane : 0;
    int total = c_lane;
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        base += __shfl_xor_sync(0xffffffffu, base, off, 64);
        total += __shfl_xor_sync(0xffffffffu, total, off, 64);
    }

    // Fill tail rows only when legacy mix matrix is requested.
    if (mix != nullptr && e == 0) {
        for (int r = total + lane; r < rows_cap; r += 64) {
            row_token[r] = 0;
            row_weight[r] = 0.0f;
        }
    }

    const int my_count = counts[e];
    if (my_count == 0) {
        return;
    }

    int cursor = base;
    const int end_slot = base + my_count;
    const int n_routes = tokens * topk;
    const uint64_t lower_mask = (1ULL << lane) - 1ULL;

    for (int chunk = 0; chunk < n_routes && cursor < end_slot; chunk += 64) {
        const int idx = chunk + lane;
        const bool match = (idx < n_routes) && (chosen_local_e[idx] == e);
        const uint64_t mask = __ballot_sync(0xffffffffffffffffULL, match);
        if (mask != 0ULL) {
            if (match) {
                const int rank = __popcll(mask & lower_mask);
                const int slot = cursor + rank;
                const int tok = idx / topk;
                const float w = chosen_w[idx];
                row_token[slot] = tok;
                row_weight[slot] = w;
                tok_slot[idx] = slot;
                tok_weight[idx] = w;
                if (mix != nullptr) {
                    mix[static_cast<long long>(tok) * rows_cap + slot] = w;
                }
            }
            cursor += __popcll(mask);
        }
    }
}

// Standalone MoE dispatch index align kernel (1:1 peer of ixformer::moe_compute_token_index).
// Single-launch, zero cudaMemset, warp-coalesced atomics for skew/extreme_sparse.
__global__ void moe_align_ids_single_block_kernel(const int *__restrict__ topk_ids,
                                                  int *__restrict__ counts,
                                                  int *__restrict__ row_token,
                                                  int *__restrict__ tok_slot,
                                                  int n_routes,
                                                  int topk,
                                                  int num_experts) {
    __shared__ int sh_counts[256];
    __shared__ int sh_cursor[256];
    __shared__ int sh_warp_totals[4];

    const int tid = static_cast<int>(threadIdx.x);
    const int nthreads = static_cast<int>(blockDim.x);
    const int lane = tid & 63;

    for (int e = tid; e < num_experts; e += nthreads) {
        sh_counts[e] = 0;
    }
    __syncthreads();

    // Pass 1: Histogram with 2-round warp-convergent ballot coalescing for skewed/extreme_sparse.
    // All 64 lanes participate in every __ballot_sync / __shfl_sync (zero warp divergence).
    for (int base = 0; base < n_routes; base += nthreads) {
        const int idx = base + tid;
        const bool active = (idx < n_routes);
        const int e = active ? topk_ids[idx] : -1;
        const bool valid = active && (e >= 0 && e < num_experts);

        // Round 1: coalesce lanes matching the first valid lane's expert id.
        const uint64_t m_valid = __ballot_sync(0xffffffffffffffffULL, valid);
        bool done = !valid;
        if (m_valid != 0ULL) {
            const int l0 = __ffsll(static_cast<long long>(m_valid)) - 1;
            const int e0 = __shfl_sync(0xffffffffu, e, l0, 64);
            const bool match0 = valid && (e == e0);
            const uint64_t mask0 = __ballot_sync(0xffffffffffffffffULL, match0);
            if (lane == l0) {
                atomicAdd(&sh_counts[e0], __popcll(mask0));
            }
            done = done || match0;
        }

        // Round 2: coalesce lanes matching the second distinct expert id (handles 2-hot skew & 80/20 collapse).
        const uint64_t m_rem = __ballot_sync(0xffffffffffffffffULL, !done);
        if (m_rem != 0ULL) {
            const int l1 = __ffsll(static_cast<long long>(m_rem)) - 1;
            const int e1 = __shfl_sync(0xffffffffu, e, l1, 64);
            const bool match1 = (!done) && (e == e1);
            const uint64_t mask1 = __ballot_sync(0xffffffffffffffffULL, match1);
            if (lane == l1) {
                atomicAdd(&sh_counts[e1], __popcll(mask1));
            }
            done = done || match1;
        }

        // Remaining distinct lanes (mostly uniform distribution -> low contention).
        if (!done) {
            atomicAdd(&sh_counts[e], 1);
        }
    }
    __syncthreads();

    // Pass 2: Exclusive prefix sum over num_experts <= 256 and write counts[].
    // 4 warps of 64 handle chunks [0..63], [64..127], [128..191], [192..255].
    if (tid < 256) {
        const int c = (tid < num_experts) ? sh_counts[tid] : 0;
        if (tid < num_experts) {
            counts[tid] = c;
        }
        // Store into sh_cursor for simple intra-warp prefix scan.
        sh_cursor[tid] = c;
    }
    __syncthreads();

    // 4 warps compute inclusive prefix within each 64-element chunk in parallel.
    if (tid < 4) {
        const int start = tid * 64;
        const int end = min(start + 64, num_experts);
        int acc = 0;
        for (int e = start; e < end; ++e) {
            const int c = sh_counts[e];
            sh_cursor[e] = acc;
            acc += c;
        }
        sh_warp_totals[tid] = acc;
    }
    __syncthreads();

    if (tid < num_experts) {
        const int w = tid >> 6;
        int off = 0;
        for (int pw = 0; pw < w; ++pw) {
            off += sh_warp_totals[pw];
        }
        sh_cursor[tid] += off;
    }
    __syncthreads();

    // Pass 3: Parallel scatter with 2-round warp-convergent ballot coalescing.
    const uint64_t lower_mask = (1ULL << lane) - 1ULL;
    for (int base = 0; base < n_routes; base += nthreads) {
        const int idx = base + tid;
        const bool active = (idx < n_routes);
        const int e = active ? topk_ids[idx] : -1;
        const bool valid = active && (e >= 0 && e < num_experts);
        int slot = -1;
        bool done = !valid;

        const uint64_t m_valid = __ballot_sync(0xffffffffffffffffULL, valid);
        if (m_valid != 0ULL) {
            const int l0 = __ffsll(static_cast<long long>(m_valid)) - 1;
            const int e0 = __shfl_sync(0xffffffffu, e, l0, 64);
            const bool match0 = valid && (e == e0);
            const uint64_t mask0 = __ballot_sync(0xffffffffffffffffULL, match0);
            int wb0 = 0;
            if (lane == l0) {
                wb0 = atomicAdd(&sh_cursor[e0], __popcll(mask0));
            }
            wb0 = __shfl_sync(0xffffffffu, wb0, l0, 64);
            if (match0) {
                slot = wb0 + __popcll(mask0 & lower_mask);
            }
            done = done || match0;
        }

        const uint64_t m_rem = __ballot_sync(0xffffffffffffffffULL, !done);
        if (m_rem != 0ULL) {
            const int l1 = __ffsll(static_cast<long long>(m_rem)) - 1;
            const int e1 = __shfl_sync(0xffffffffu, e, l1, 64);
            const bool match1 = (!done) && (e == e1);
            const uint64_t mask1 = __ballot_sync(0xffffffffffffffffULL, match1);
            int wb1 = 0;
            if (lane == l1) {
                wb1 = atomicAdd(&sh_cursor[e1], __popcll(mask1));
            }
            wb1 = __shfl_sync(0xffffffffu, wb1, l1, 64);
            if (match1) {
                slot = wb1 + __popcll(mask1 & lower_mask);
            }
            done = done || match1;
        }

        if (!done) {
            slot = atomicAdd(&sh_cursor[e], 1);
        }
        if (slot >= 0) {
            row_token[slot] = idx / topk;
            tok_slot[idx] = slot;
        }
    }
}

// Token-major read-once BF16 dispatch expand kernel using native ivcore11 64-bit uint2 (4 bf16).
// On ivcore11 (warp=64), uint2 = 512B/warp avoids uint4 (1024B/warp) LSU replay stalls (~1.8x faster!).
__global__ void moe_expand_bf16_vec4_kernel(const __nv_bfloat16 *__restrict__ x,
                                            const int *__restrict__ tok_slot,
                                            __nv_bfloat16 *__restrict__ out,
                                            int tokens,
                                            int topk,
                                            int hidden_vec4) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) {
        return;
    }
    __shared__ int sh_slots[kRouterMaxTopK];
    __shared__ int sh_n_active;
    if (threadIdx.x == 0) {
        int n = 0;
        const int base = t * topk;
        for (int k = 0; k < topk; ++k) {
            const int s = tok_slot[base + k];
            if (s >= 0) {
                sh_slots[n++] = s;
            }
        }
        sh_n_active = n;
    }
    __syncthreads();
    const int n_active = sh_n_active;
    if (n_active == 0) {
        return;
    }

    const uint2 *src2 = reinterpret_cast<const uint2 *>(x) + static_cast<long long>(t) * hidden_vec4;
    uint2 *dst2 = reinterpret_cast<uint2 *>(out);
    const int idx = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x);

    for (int i = idx; i < hidden_vec4; i += stride) {
        const uint2 v = src2[i];
        for (int k = 0; k < n_active; ++k) {
            dst2[static_cast<long long>(sh_slots[k]) * hidden_vec4 + i] = v;
        }
    }
}

// Token-major read-once fused BF16 -> INT8 quant + scatter to active tok_slot[t,k].
// Uses native ivcore11 uint2 loads (512B/warp) and uint32_t stores (256B/warp) with 512 threads (8 warps).
constexpr int kExpandQuantThreads = 512; // 8 warps of 64 lanes

__global__ void moe_expand_quant_i8_bf16_4096_kernel(const __nv_bfloat16 *__restrict__ x,
                                                     const int *__restrict__ tok_slot,
                                                     int8_t *__restrict__ out_i8,
                                                     float *__restrict__ out_scale,
                                                     int tokens,
                                                     int topk,
                                                     int hidden) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) {
        return;
    }
    __shared__ int sh_slots[kRouterMaxTopK];
    __shared__ int sh_n_active;
    __shared__ float sh_max[8];
    const int tid = static_cast<int>(threadIdx.x);
    if (tid == 0) {
        int n = 0;
        const int base = t * topk;
        for (int k = 0; k < topk; ++k) {
            const int s = tok_slot[base + k];
            if (s >= 0) {
                sh_slots[n++] = s;
            }
        }
        sh_n_active = n;
    }
    __syncthreads();
    const int n_active = sh_n_active;
    if (n_active == 0) {
        return;
    }

    const uint2 *src2 = reinterpret_cast<const uint2 *>(x + static_cast<long long>(t) * hidden);
    // hidden == 4096 -> 1024 uint2s -> 2 uint2s (8 bf16) per thread across 512 threads.
    const uint2 raw0 = src2[tid];
    const uint2 raw1 = src2[tid + 512];

    const __nv_bfloat162 *bp0 = reinterpret_cast<const __nv_bfloat162 *>(&raw0);
    const __nv_bfloat162 *bp1 = reinterpret_cast<const __nv_bfloat162 *>(&raw1);

    const float2 f0 = __bfloat1622float2(bp0[0]);
    const float2 f1 = __bfloat1622float2(bp0[1]);
    const float2 f2 = __bfloat1622float2(bp1[0]);
    const float2 f3 = __bfloat1622float2(bp1[1]);

    float local_max = fmaxf(fmaxf(fabsf(f0.x), fabsf(f0.y)), fmaxf(fabsf(f1.x), fabsf(f1.y)));
    local_max = fmaxf(local_max, fmaxf(fmaxf(fabsf(f2.x), fabsf(f2.y)), fmaxf(fabsf(f3.x), fabsf(f3.y))));

#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 64));
    }
    if ((tid & 63) == 0) {
        sh_max[tid >> 6] = local_max;
    }
    __syncthreads();

    float row_max = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
    row_max = fmaxf(row_max, fmaxf(fmaxf(sh_max[4], sh_max[5]), fmaxf(sh_max[6], sh_max[7])));
    float scale = row_max / 127.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    const float inv_scale = 1.0f / scale;

    int8_t q0_arr[4] = {
        quant_i8_sym(f0.x, inv_scale), quant_i8_sym(f0.y, inv_scale),
        quant_i8_sym(f1.x, inv_scale), quant_i8_sym(f1.y, inv_scale)};
    int8_t q1_arr[4] = {
        quant_i8_sym(f2.x, inv_scale), quant_i8_sym(f2.y, inv_scale),
        quant_i8_sym(f3.x, inv_scale), quant_i8_sym(f3.y, inv_scale)};
    const uint32_t q0 = *reinterpret_cast<const uint32_t *>(q0_arr);
    const uint32_t q1 = *reinterpret_cast<const uint32_t *>(q1_arr);

    const int n4 = hidden >> 2; // 1024 uint32_t per row
    uint32_t *out4 = reinterpret_cast<uint32_t *>(out_i8);
    for (int k = 0; k < n_active; ++k) {
        const int s = sh_slots[k];
        if (tid == 0) {
            out_scale[s] = scale;
        }
        uint32_t *dst4 = out4 + static_cast<long long>(s) * n4;
        dst4[tid] = q0;
        dst4[tid + 512] = q1;
    }
}

// 64-bit uint2 coalesced BF16 token dispatch gather kernel (native ivcore11 LSU width).
__global__ void moe_gather_bf16_vec4_kernel(const __nv_bfloat16 *__restrict__ x,
                                            const int *__restrict__ row_token,
                                            __nv_bfloat16 *__restrict__ out,
                                            int live_rows,
                                            int hidden_vec4) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= live_rows) {
        return;
    }
    const int tok = row_token[r];
    const uint2 *src = reinterpret_cast<const uint2 *>(x) + static_cast<long long>(tok) * hidden_vec4;
    uint2 *dst = reinterpret_cast<uint2 *>(out) + static_cast<long long>(r) * hidden_vec4;

    const int idx = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x);
    for (int i = idx; i < hidden_vec4; i += stride) {
        dst[i] = src[i];
    }
}

// Fused 128-bit uint4 coalesced gather + per-channel symmetric INT8 quant kernel.
// Replaces embedding(row_token, x) + per_channel_quant_i8_(packed_act, act_i8, act_scale).
constexpr int kGatherQuantThreads = 256; // 4 warps of 64 lanes

__global__ void moe_gather_quant_i8_bf16_4096_kernel(const __nv_bfloat16 *__restrict__ x,
                                                     const int *__restrict__ row_token,
                                                     int8_t *__restrict__ out_i8,
                                                     float *__restrict__ out_scale,
                                                     int live_rows,
                                                     int hidden) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= live_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = row_token[r];
    const int n8 = hidden >> 3; // number of uint4 (8 bf16) chunks

    const uint4 *src4 = reinterpret_cast<const uint4 *>(x + static_cast<long long>(tok) * hidden);
    uint2 *dst2 = reinterpret_cast<uint2 *>(out_i8 + static_cast<long long>(r) * hidden);

    // Fast specialized register path for hidden == 4096 (n8 == 512 = 2 * 256):
    // 100% coalesced uint4 loads, ZERO shared memory for activations!
    const uint4 raw0 = src4[tid];
    const uint4 raw1 = src4[tid + 256];

    const __nv_bfloat162 *bp0 = reinterpret_cast<const __nv_bfloat162 *>(&raw0);
    const __nv_bfloat162 *bp1 = reinterpret_cast<const __nv_bfloat162 *>(&raw1);

    float v[16];
    float local_max = 0.0f;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(bp0[j]);
        v[2 * j] = f.x;
        v[2 * j + 1] = f.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float2 f = __bfloat1622float2(bp1[j]);
        v[8 + 2 * j] = f.x;
        v[8 + 2 * j + 1] = f.y;
        local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
    }

    // 64-lane warp reduction + 4-warp shared reduction.
    __shared__ float sh_max[4];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 64));
    }
    const int lane = tid & 63;
    const int warp = tid >> 6;
    if (lane == 0) {
        sh_max[warp] = local_max;
    }
    __syncthreads();

    float row_max = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
    float scale = row_max / 127.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        out_scale[r] = scale;
    }

    // Pack 8 int8 -> uint2 (coalesced 8-byte store per pass).
    int8_t q0[8];
    int8_t q1[8];
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        q0[j] = quant_i8_sym(v[j], inv_scale);
        q1[j] = quant_i8_sym(v[8 + j], inv_scale);
    }
    dst2[tid] = *reinterpret_cast<const uint2 *>(q0);
    dst2[tid + 256] = *reinterpret_cast<const uint2 *>(q1);
}

// Generic fused gather + per-channel INT8 quant for arbitrary hidden % 8 == 0.
__global__ void moe_gather_quant_i8_bf16_generic_kernel(const __nv_bfloat16 *__restrict__ x,
                                                        const int *__restrict__ row_token,
                                                        int8_t *__restrict__ out_i8,
                                                        float *__restrict__ out_scale,
                                                        int live_rows,
                                                        int hidden) {
    const int r = static_cast<int>(blockIdx.x);
    if (r >= live_rows) {
        return;
    }
    const int tid = static_cast<int>(threadIdx.x);
    const int tok = row_token[r];
    const int n8 = hidden >> 3;

    const uint4 *src4 = reinterpret_cast<const uint4 *>(x + static_cast<long long>(tok) * hidden);
    uint2 *dst2 = reinterpret_cast<uint2 *>(out_i8 + static_cast<long long>(r) * hidden);

    float local_max = 0.0f;
    for (int i = tid; i < n8; i += kGatherQuantThreads) {
        const uint4 raw = src4[i];
        const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            local_max = fmaxf(local_max, fmaxf(fabsf(f.x), fabsf(f.y)));
        }
    }

    __shared__ float sh_max[4];
#pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, off, 64));
    }
    if ((tid & 63) == 0) {
        sh_max[tid >> 6] = local_max;
    }
    __syncthreads();

    float row_max = fmaxf(fmaxf(sh_max[0], sh_max[1]), fmaxf(sh_max[2], sh_max[3]));
    float scale = row_max / 127.0f;
    if (scale < 1e-8f) {
        scale = 1e-8f;
    }
    const float inv_scale = 1.0f / scale;
    if (tid == 0) {
        out_scale[r] = scale;
    }

    for (int i = tid; i < n8; i += kGatherQuantThreads) {
        const uint4 raw = src4[i];
        const __nv_bfloat162 *bp = reinterpret_cast<const __nv_bfloat162 *>(&raw);
        int8_t q[8];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __bfloat1622float2(bp[j]);
            q[2 * j] = quant_i8_sym(f.x, inv_scale);
            q[2 * j + 1] = quant_i8_sym(f.y, inv_scale);
        }
        dst2[i] = *reinterpret_cast<const uint2 *>(q);
    }
}

// O(topk) native ivcore11 32-bit bf162 (256B/warp) vectorized BF16 token combine.
// Eliminates O(tokens * live_rows) scan, SGLang's index_select copy, and uint4 LSU replay stalls (~1.9x faster!).
__global__ void moe_scatter_add_v2_bf16_vec2_kernel(const __nv_bfloat16 *__restrict__ down,
                                                    const int *__restrict__ tok_slot,
                                                    const float *__restrict__ tok_weight,
                                                    __nv_bfloat16 *__restrict__ out,
                                                    int tokens,
                                                    int topk,
                                                    int hidden_vec2) {
    const int t = static_cast<int>(blockIdx.x);
    if (t >= tokens) {
        return;
    }
    __shared__ int sh_slots[kRouterMaxTopK];
    __shared__ float sh_weights[kRouterMaxTopK];
    __shared__ int sh_n_active;
    if (threadIdx.x == 0) {
        int n = 0;
        const int base = t * topk;
        for (int k = 0; k < topk; ++k) {
            const int s = tok_slot[base + k];
            if (s >= 0) {
                sh_slots[n] = s;
                sh_weights[n] = tok_weight[base + k];
                ++n;
            }
        }
        sh_n_active = n;
    }
    __syncthreads();

    const int idx = static_cast<int>(blockIdx.y) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (idx >= hidden_vec2) {
        return;
    }
    const int n_active = sh_n_active;

    __nv_bfloat162 *dst2 = reinterpret_cast<__nv_bfloat162 *>(out) + static_cast<long long>(t) * hidden_vec2;
    const int stride = static_cast<int>(gridDim.y) * static_cast<int>(blockDim.x);

    if (n_active == 0) {
        const __nv_bfloat162 z = __floats2bfloat162_rn(0.0f, 0.0f);
        for (int i = idx; i < hidden_vec2; i += stride) {
            dst2[i] = z;
        }
        return;
    }

    const __nv_bfloat162 *down2 = reinterpret_cast<const __nv_bfloat162 *>(down);
    for (int i = idx; i < hidden_vec2; i += stride) {
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (int k = 0; k < n_active; ++k) {
            const float2 f = __bfloat1622float2(down2[static_cast<long long>(sh_slots[k]) * hidden_vec2 + i]);
            const float w = sh_weights[k];
            acc0 = fmaf(w, f.x, acc0);
            acc1 = fmaf(w, f.y, acc1);
        }
        dst2[i] = __floats2bfloat162_rn(acc0, acc1);
    }
}

} // namespace

extern "C" int dsv4_moe_route_f32_v2(const void *logits,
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
                                     int *chosen_local_e,
                                     float *chosen_w,
                                     int *counts,
                                     int *row_token,
                                     float *row_weight,
                                     int *tok_slot,
                                     float *tok_weight,
                                     float *mix,
                                     void *stream) {
    const int local_experts = tp_size > 0 ? n_experts / tp_size : 0;
    if (tokens <= 0 || n_experts <= 0 || n_experts > 256 || topk <= 0 || topk > kRouterMaxTopK
        || tp_size <= 0 || n_experts % tp_size != 0 || local_experts <= 0 || local_experts > 64
        || rows_cap < tokens * topk) {
        return -1;
    }
    if (hash_mode && (tid2eid == nullptr || token_ids == nullptr)) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);

    // Path A: Single fused kernel for decode / small batches (zero cudaMemset, zero scratch!).
    if (tokens <= 16 && local_experts <= 32 && mix == nullptr) {
        const int threads = tokens * 64;
        if (!hash_mode && n_experts == 256 && topk == 6) {
            router_fused_fast_topk6_kernel<<<1, threads, 0, s>>>(
                static_cast<const float *>(logits),
                static_cast<const float *>(bias),
                tokens,
                tp_size,
                tp_rank,
                renormalize,
                routed_scale,
                local_experts,
                counts,
                row_token,
                row_weight,
                tok_slot,
                tok_weight);
        } else {
            router_fused_small_kernel<<<1, threads, 0, s>>>(
                static_cast<const float *>(logits),
                static_cast<const float *>(bias),
                static_cast<const long long *>(tid2eid),
                static_cast<const long long *>(token_ids),
                tokens,
                n_experts,
                topk,
                tp_size,
                tp_rank,
                hash_mode,
                renormalize,
                routed_scale,
                local_experts,
                counts,
                row_token,
                row_weight,
                tok_slot,
                tok_weight);
        }
        return cudaGetLastError() == cudaSuccess ? 0 : -1;
    }

    // Path B: Two-pass parallel router (warp-64 TopK + parallel 64-bit ballot emit).
    if (chosen_local_e == nullptr || chosen_w == nullptr) {
        return -1;
    }
    cudaMemsetAsync(counts, 0, static_cast<size_t>(local_experts) * sizeof(int), s);
    if (!hash_mode && n_experts == 256 && topk == 6) {
        router_topk_warp64_topk6_kernel<<<tokens, 64, 0, s>>>(
            static_cast<const float *>(logits),
            static_cast<const float *>(bias),
            tokens,
            tp_size,
            tp_rank,
            renormalize,
            routed_scale,
            chosen_local_e,
            chosen_w,
            tok_slot,
            tok_weight,
            counts);
    } else {
        router_topk_warp64_kernel<<<tokens, 64, 0, s>>>(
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
            renormalize,
            routed_scale,
            chosen_local_e,
            chosen_w,
            tok_slot,
            tok_weight,
            counts);
    }
    router_emit_parallel_kernel<<<local_experts, 64, 0, s>>>(
        chosen_local_e,
        chosen_w,
        counts,
        tokens,
        topk,
        local_experts,
        rows_cap,
        row_token,
        row_weight,
        tok_slot,
        tok_weight,
        mix);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_moe_align_ids(const void *topk_ids,
                                  void *counts,
                                  void *row_token,
                                  void *tok_slot,
                                  int tokens,
                                  int topk,
                                  int num_experts,
                                  void *stream) {
    if (tokens <= 0 || topk <= 0 || num_experts <= 0 || num_experts > 256) {
        return -1;
    }
    const int n_routes = tokens * topk;
    const int threads = (n_routes <= 256) ? 256 : 1024;
    auto s = reinterpret_cast<cudaStream_t>(stream);
    moe_align_ids_single_block_kernel<<<1, threads, 0, s>>>(
        static_cast<const int *>(topk_ids),
        static_cast<int *>(counts),
        static_cast<int *>(row_token),
        static_cast<int *>(tok_slot),
        n_routes,
        topk,
        num_experts);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_moe_gather_bf16(const void *x,
                                    const void *row_token,
                                    void *out,
                                    int live_rows,
                                    int hidden,
                                    void *stream) {
    if (live_rows <= 0 || hidden <= 0 || (hidden & 3) != 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0u
        || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u) {
        return -1;
    }
    const int hidden_vec4 = hidden >> 2;
    int threads = 1024;
    int blocks_y = 1;
    if (live_rows <= 8 && hidden_vec4 >= 1024) {
        threads = 256;
        blocks_y = 4;
    } else if (live_rows <= 32 && hidden_vec4 >= 1024) {
        threads = 512;
        blocks_y = 2;
    } else if (hidden_vec4 < 1024) {
        threads = 256;
        blocks_y = (hidden_vec4 + threads - 1) / threads;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    moe_gather_bf16_vec4_kernel<<<dim3(live_rows, blocks_y), threads, 0, s>>>(
        static_cast<const __nv_bfloat16 *>(x),
        static_cast<const int *>(row_token),
        static_cast<__nv_bfloat16 *>(out),
        live_rows,
        hidden_vec4);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_moe_gather_quant_i8_bf16(const void *x,
                                             const void *row_token,
                                             void *out_i8,
                                             void *out_scale,
                                             int live_rows,
                                             int hidden,
                                             void *stream) {
    if (live_rows <= 0 || hidden <= 0 || (hidden & 7) != 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u
        || (reinterpret_cast<uintptr_t>(out_i8) & 7u) != 0u) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    if (hidden == 4096) {
        moe_gather_quant_i8_bf16_4096_kernel<<<live_rows, kGatherQuantThreads, 0, s>>>(
            static_cast<const __nv_bfloat16 *>(x),
            static_cast<const int *>(row_token),
            static_cast<int8_t *>(out_i8),
            static_cast<float *>(out_scale),
            live_rows,
            hidden);
    } else {
        moe_gather_quant_i8_bf16_generic_kernel<<<live_rows, kGatherQuantThreads, 0, s>>>(
            static_cast<const __nv_bfloat16 *>(x),
            static_cast<const int *>(row_token),
            static_cast<int8_t *>(out_i8),
            static_cast<float *>(out_scale),
            live_rows,
            hidden);
    }
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_moe_expand_bf16(const void *x,
                                    const void *tok_slot,
                                    void *out,
                                    int tokens,
                                    int topk,
                                    int hidden,
                                    void *stream) {
    if (tokens <= 0 || topk <= 0 || topk > kRouterMaxTopK || hidden <= 0 || (hidden & 3) != 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0u
        || (reinterpret_cast<uintptr_t>(out) & 7u) != 0u) {
        return -1;
    }
    const int hidden_vec4 = hidden >> 2;
    int threads = 1024;
    int blocks_y = 1;
    if (tokens <= 8 && hidden_vec4 >= 1024) {
        threads = 256;
        blocks_y = 4;
    } else if (tokens <= 32 && hidden_vec4 >= 1024) {
        threads = 512;
        blocks_y = 2;
    } else if (hidden_vec4 < 1024) {
        threads = 256;
        blocks_y = (hidden_vec4 + threads - 1) / threads;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    moe_expand_bf16_vec4_kernel<<<dim3(tokens, blocks_y), threads, 0, s>>>(
        static_cast<const __nv_bfloat16 *>(x),
        static_cast<const int *>(tok_slot),
        static_cast<__nv_bfloat16 *>(out),
        tokens,
        topk,
        hidden_vec4);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_moe_expand_quant_i8_bf16(const void *x,
                                             const void *tok_slot,
                                             void *out_i8,
                                             void *out_scale,
                                             int tokens,
                                             int topk,
                                             int hidden,
                                             void *stream) {
    if (tokens <= 0 || topk <= 0 || topk > kRouterMaxTopK || hidden != 4096) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(x) & 7u) != 0u
        || (reinterpret_cast<uintptr_t>(out_i8) & 3u) != 0u) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    moe_expand_quant_i8_bf16_4096_kernel<<<tokens, kExpandQuantThreads, 0, s>>>(
        static_cast<const __nv_bfloat16 *>(x),
        static_cast<const int *>(tok_slot),
        static_cast<int8_t *>(out_i8),
        static_cast<float *>(out_scale),
        tokens,
        topk,
        hidden);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_moe_scatter_add_v2_bf16(const void *down,
                                            const void *tok_slot,
                                            const void *tok_weight,
                                            void *out,
                                            int tokens,
                                            int topk,
                                            int hidden,
                                            void *stream) {
    if (tokens <= 0 || topk <= 0 || topk > kRouterMaxTopK || hidden <= 0 || (hidden & 1) != 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(down) & 3u) != 0u
        || (reinterpret_cast<uintptr_t>(out) & 3u) != 0u) {
        return -1;
    }
    const int hidden_vec2 = hidden >> 1;
    int threads = 512;
    int blocks_y = 1;
    if (tokens <= 8 && hidden_vec2 >= 2048) {
        threads = 512;
        blocks_y = 4;
    } else if (tokens <= 32 && hidden_vec2 >= 2048) {
        threads = 512;
        blocks_y = 2;
    } else if (hidden_vec2 < 512) {
        threads = 256;
        blocks_y = (hidden_vec2 + threads - 1) / threads;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    moe_scatter_add_v2_bf16_vec2_kernel<<<dim3(tokens, blocks_y), threads, 0, s>>>(
        static_cast<const __nv_bfloat16 *>(down),
        static_cast<const int *>(tok_slot),
        static_cast<const float *>(tok_weight),
        static_cast<__nv_bfloat16 *>(out),
        tokens,
        topk,
        hidden_vec2);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

namespace {

__device__ __forceinline__ void argmax_warp64_reduce(float &val, int &idx) {
#pragma unroll
    for (int offset = 32; offset >= 1; offset >>= 1) {
        const float ov = __shfl_down_sync(0xFFFFFFFFu, val, offset, 64);
        const int oi = __shfl_down_sync(0xFFFFFFFFu, idx, offset, 64);
        if (ov > val || (ov == val && oi < idx)) {
            val = ov;
            idx = oi;
        }
    }
}

constexpr int kArgmaxThreads = 512; // 8 x 64-lane warps on ivcore11
constexpr int kArgmaxWarps = kArgmaxThreads / 64;

__global__ void argmax_bf16_batched_kernel(const __nv_bfloat16 *__restrict__ logits,
                                           int64_t *__restrict__ out_ids,
                                           int vocab) {
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16 *row_ptr = logits + static_cast<size_t>(row) * static_cast<size_t>(vocab);

    float best_val = -3.402823466e+38f;
    int best_idx = 0;

    const int vec_n = vocab >> 2;
    const uint2 *vec_ptr = reinterpret_cast<const uint2 *>(row_ptr);
    for (int vi = tid; vi < vec_n; vi += kArgmaxThreads) {
        const uint2 v = vec_ptr[vi];
        const __nv_bfloat162 p0 = *reinterpret_cast<const __nv_bfloat162 *>(&v.x);
        const __nv_bfloat162 p1 = *reinterpret_cast<const __nv_bfloat162 *>(&v.y);
        const float f0 = __bfloat162float(p0.x);
        const float f1 = __bfloat162float(p0.y);
        const float f2 = __bfloat162float(p1.x);
        const float f3 = __bfloat162float(p1.y);
        const int base = vi << 2;
        if (f0 > best_val || (f0 == best_val && base < best_idx)) {
            best_val = f0;
            best_idx = base;
        }
        if (f1 > best_val || (f1 == best_val && (base + 1) < best_idx)) {
            best_val = f1;
            best_idx = base + 1;
        }
        if (f2 > best_val || (f2 == best_val && (base + 2) < best_idx)) {
            best_val = f2;
            best_idx = base + 2;
        }
        if (f3 > best_val || (f3 == best_val && (base + 3) < best_idx)) {
            best_val = f3;
            best_idx = base + 3;
        }
    }
    for (int i = (vec_n << 2) + tid; i < vocab; i += kArgmaxThreads) {
        const float f = __bfloat162float(row_ptr[i]);
        if (f > best_val || (f == best_val && i < best_idx)) {
            best_val = f;
            best_idx = i;
        }
    }

    argmax_warp64_reduce(best_val, best_idx);
    __shared__ float s_val[kArgmaxWarps];
    __shared__ int s_idx[kArgmaxWarps];
    const int warp = tid >> 6;
    const int lane = tid & 63;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < kArgmaxWarps) ? s_val[lane] : -3.402823466e+38f;
        int wi = (lane < kArgmaxWarps) ? s_idx[lane] : vocab;
        argmax_warp64_reduce(wv, wi);
        if (lane == 0) {
            out_ids[row] = static_cast<int64_t>(wi);
        }
    }
}

__global__ void markov_add_argmax_bf16_kernel(const __nv_bfloat16 *__restrict__ logits,
                                              const __nv_bfloat16 *__restrict__ bias,
                                              int64_t *__restrict__ out_ids,
                                              int block_size,
                                              int step_idx,
                                              int vocab) {
    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const __nv_bfloat16 *l_ptr = logits + static_cast<size_t>(b * block_size + step_idx) * static_cast<size_t>(vocab);
    const __nv_bfloat16 *b_ptr = bias + static_cast<size_t>(b) * static_cast<size_t>(vocab);

    float best_val = -3.402823466e+38f;
    int best_idx = 0;

    const int vec_n = vocab >> 2;
    const uint2 *lv_ptr = reinterpret_cast<const uint2 *>(l_ptr);
    const uint2 *bv_ptr = reinterpret_cast<const uint2 *>(b_ptr);
    for (int vi = tid; vi < vec_n; vi += kArgmaxThreads) {
        const uint2 lv = lv_ptr[vi];
        const uint2 bv = bv_ptr[vi];
        const __nv_bfloat162 lp0 = *reinterpret_cast<const __nv_bfloat162 *>(&lv.x);
        const __nv_bfloat162 lp1 = *reinterpret_cast<const __nv_bfloat162 *>(&lv.y);
        const __nv_bfloat162 bp0 = *reinterpret_cast<const __nv_bfloat162 *>(&bv.x);
        const __nv_bfloat162 bp1 = *reinterpret_cast<const __nv_bfloat162 *>(&bv.y);
        const float f0 = __bfloat162float(__float2bfloat16(__bfloat162float(lp0.x) + __bfloat162float(bp0.x)));
        const float f1 = __bfloat162float(__float2bfloat16(__bfloat162float(lp0.y) + __bfloat162float(bp0.y)));
        const float f2 = __bfloat162float(__float2bfloat16(__bfloat162float(lp1.x) + __bfloat162float(bp1.x)));
        const float f3 = __bfloat162float(__float2bfloat16(__bfloat162float(lp1.y) + __bfloat162float(bp1.y)));
        const int base = vi << 2;
        if (f0 > best_val || (f0 == best_val && base < best_idx)) {
            best_val = f0;
            best_idx = base;
        }
        if (f1 > best_val || (f1 == best_val && (base + 1) < best_idx)) {
            best_val = f1;
            best_idx = base + 1;
        }
        if (f2 > best_val || (f2 == best_val && (base + 2) < best_idx)) {
            best_val = f2;
            best_idx = base + 2;
        }
        if (f3 > best_val || (f3 == best_val && (base + 3) < best_idx)) {
            best_val = f3;
            best_idx = base + 3;
        }
    }
    for (int i = (vec_n << 2) + tid; i < vocab; i += kArgmaxThreads) {
        const float f = __bfloat162float(__float2bfloat16(__bfloat162float(l_ptr[i]) + __bfloat162float(b_ptr[i])));
        if (f > best_val || (f == best_val && i < best_idx)) {
            best_val = f;
            best_idx = i;
        }
    }

    argmax_warp64_reduce(best_val, best_idx);
    __shared__ float s_val[kArgmaxWarps];
    __shared__ int s_idx[kArgmaxWarps];
    const int warp = tid >> 6;
    const int lane = tid & 63;
    if (lane == 0) {
        s_val[warp] = best_val;
        s_idx[warp] = best_idx;
    }
    __syncthreads();
    if (warp == 0) {
        float wv = (lane < kArgmaxWarps) ? s_val[lane] : -3.402823466e+38f;
        int wi = (lane < kArgmaxWarps) ? s_idx[lane] : vocab;
        argmax_warp64_reduce(wv, wi);
        if (lane == 0) {
            out_ids[b] = static_cast<int64_t>(wi);
        }
    }
}

} // namespace

extern "C" int dsv4_argmax_bf16_batched(const void *logits,
                                        void *out_ids,
                                        int batch,
                                        int vocab,
                                        void *stream) {
    if (batch <= 0 || vocab <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(logits) & 7u) != 0u || (vocab & 3) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    argmax_bf16_batched_kernel<<<batch, kArgmaxThreads, 0, s>>>(
        static_cast<const __nv_bfloat16 *>(logits),
        static_cast<int64_t *>(out_ids),
        vocab);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" int dsv4_markov_add_argmax_bf16(const void *logits,
                                           const void *bias,
                                           void *out_ids,
                                           int batch,
                                           int block_size,
                                           int step_idx,
                                           int vocab,
                                           void *stream) {
    if (batch <= 0 || block_size <= 0 || step_idx < 0 || step_idx >= block_size || vocab <= 0) {
        return -1;
    }
    if ((reinterpret_cast<uintptr_t>(logits) & 7u) != 0u
        || (reinterpret_cast<uintptr_t>(bias) & 7u) != 0u
        || (vocab & 3) != 0) {
        return -1;
    }
    auto s = reinterpret_cast<cudaStream_t>(stream);
    markov_add_argmax_bf16_kernel<<<batch, kArgmaxThreads, 0, s>>>(
        static_cast<const __nv_bfloat16 *>(logits),
        static_cast<const __nv_bfloat16 *>(bias),
        static_cast<int64_t *>(out_ids),
        block_size,
        step_idx,
        vocab);
    return cudaGetLastError() == cudaSuccess ? 0 : -1;
}

extern "C" const char *dsv4_kernels_abi_tag(void) {
    return "dsv4-kernels-11";
}
