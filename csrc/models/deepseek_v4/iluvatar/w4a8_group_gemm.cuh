#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>

namespace {

typedef int32_t v2i32_t __attribute__((ext_vector_type(2)));
typedef int32_t v4i32_t __attribute__((ext_vector_type(4)));

template <typename T>
__device__ __forceinline__ T store_from_float(float value);

template <>
__device__ __forceinline__ __half store_from_float<__half>(float value) {
    return __float2half(value);
}

template <>
__device__ __forceinline__ __nv_bfloat16 store_from_float<__nv_bfloat16>(float value) {
    return __float2bfloat16(value);
}

// SWAR 4-nibble sign-extension from 4-bit two's complement [0..15] -> int8x4 [-8..7]
// Zero inter-byte carry: 0x08 * 0x1E = 0xF0 < 0x100.
__device__ __forceinline__ int unpack_lo_nibbles_s8x4(uint32_t w) {
    const uint32_t lo = w & 0x0F0F0F0Fu;
    return static_cast<int>(lo | ((lo & 0x08080808u) * 0x1Eu));
}

__device__ __forceinline__ int unpack_hi_nibbles_s8x4(uint32_t w) {
    const uint32_t hi = (w >> 4) & 0x0F0F0F0Fu;
    return static_cast<int>(hi | ((hi & 0x08080808u) * 0x1Eu));
}

// Each tile descriptor maps one blockIdx.y to a slice of up to kW4A8TileRows
// rows belonging to a single active expert. This gives 1-launch fused dispatch
// with automatic load balancing across uniform, skewed, and extreme-sparse
// token distributions.
struct W4A8TileDesc {
    int32_t expert;
    int32_t row0;
    int32_t rows;
};

constexpr int kW4A8WarpsPerBlock = 8;
constexpr int kW4A8ColsPerWarp = 4;
constexpr int kW4A8BlockN = kW4A8WarpsPerBlock * kW4A8ColsPerWarp; // 32 output cols per block (DP4A GEMV path)
constexpr int kW4A8TileRows = 4;                                    // 4 rows per tile (DP4A GEMV path)

// Hardware BI-V150 INT8 Tensor Core (16x16x32) W4A8 kernel:
// - 4 wavefronts (256 threads) per block, each 64-lane wavefront computes
//   1 N-tile of 16 cols -> 64 output cols x 16 rows per block (high CU occupancy).
// - K_TILE = 256 (128 packed bytes/row): 8 consecutive threads load 128 contiguous
//   bytes (8 x uint4 = 1 full 128B HBM cache line) per weight row into shared memory,
//   then execute 8 hardware __ivcorex_matrix_mad_i32x4_i8x8 TCU ops per barrier.
constexpr int kW4A8TcuWavefronts = 4;
constexpr int kW4A8TcuThreads = kW4A8TcuWavefronts * 64; // 256 threads
constexpr int kW4A8TcuTileM = 16;
constexpr int kW4A8TcuBlockN = kW4A8TcuWavefronts * 16;  // 64 cols per block

template <typename T>
__device__ __forceinline__ void w4a8_tcu_compute_tile(T *__restrict__ out,
                                                      const int8_t *__restrict__ input,
                                                      const int8_t *__restrict__ expert_weight,
                                                      const float *__restrict__ input_scale,
                                                      const float *__restrict__ expert_w_scale,
                                                      int row0,
                                                      int mrows,
                                                      int n,
                                                      int k,
                                                      int k_packed) {
    __shared__ int8_t s_a[kW4A8TcuTileM][256];
    __shared__ uint32_t s_b[kW4A8TcuBlockN][33]; // 64 cols x 32 packed uint32 (128 B = 256 int4) + 1 pad

    const int tid = static_cast<int>(threadIdx.x);
    const int wf = tid >> 6;          // 0..3
    const int lane = tid & 63;        // 0..63
    const int col_or_k = lane & 15;   // 0..15
    const int grp = lane >> 4;        // 0..3

    const int block_col0 = static_cast<int>(blockIdx.x) * kW4A8TcuBlockN;
    const int sb_c = wf * 16 + col_or_k;
    const int col = block_col0 + sb_c;
    const bool valid = (col < n);

    v4i32_t acc = {0, 0, 0, 0};

    // Coalesced A tile loader: 16 consecutive threads load 256 contiguous bytes (16 x uint4) per row.
    const int load_r = tid >> 4;          // 0..15
    const int load_c16 = (tid & 15) * 16; // 0, 16, ..., 240
    const int8_t *a_load_base = (load_r < mrows)
        ? (input + static_cast<long long>(row0 + load_r) * k + load_c16)
        : nullptr;

    // Coalesced B tile loader: 8 consecutive threads load 128 contiguous bytes (8 x uint4) per row.
    // 256 threads cover 32 rows per pass -> 2 passes cover all 64 rows.
    const int b_row0 = tid >> 3;          // 0..31
    const int b_row1 = b_row0 + 32;       // 32..63
    const int b_u4_idx = tid & 7;         // 0..7 (each uint4 = 16 bytes -> 128 bytes/row)
    const int b_col0 = block_col0 + b_row0;
    const int b_col1 = block_col0 + b_row1;
    const uint4 *b_base0 = (b_col0 < n)
        ? reinterpret_cast<const uint4 *>(expert_weight + static_cast<long long>(b_col0) * k_packed + b_u4_idx * 16)
        : nullptr;
    const uint4 *b_base1 = (b_col1 < n)
        ? reinterpret_cast<const uint4 *>(expert_weight + static_cast<long long>(b_col1) * k_packed + b_u4_idx * 16)
        : nullptr;

    for (int k_base = 0; k_base < k; k_base += 256) {
        if (a_load_base != nullptr && k_base + load_c16 + 16 <= k) {
            *reinterpret_cast<uint4 *>(&s_a[load_r][load_c16]) =
                *reinterpret_cast<const uint4 *>(a_load_base + k_base);
        } else {
            *reinterpret_cast<uint4 *>(&s_a[load_r][load_c16]) = make_uint4(0u, 0u, 0u, 0u);
        }

        const int k_u4 = k_base >> 5; // k_base/2 bytes / 16 bytes = k_base/32 uint4s
        if (b_base0 != nullptr) {
            const uint4 v = b_base0[k_u4];
            uint32_t *dst = &s_b[b_row0][b_u4_idx * 4];
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        if (b_base1 != nullptr) {
            const uint4 v = b_base1[k_u4];
            uint32_t *dst = &s_b[b_row1][b_u4_idx * 4];
            dst[0] = v.x;
            dst[1] = v.y;
            dst[2] = v.z;
            dst[3] = v.w;
        }
        __syncthreads();

        const int r0 = grp * 4;
#pragma unroll
        for (int kt = 0; kt < 8; ++kt) {
            const int k_off = kt * 32 + col_or_k;
            const uint32_t a0 = static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 0][k_off]))
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 1][k_off])) << 8)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 2][k_off])) << 16)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 3][k_off])) << 24);
            const uint32_t a1 = static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 0][k_off + 16]))
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 1][k_off + 16])) << 8)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 2][k_off + 16])) << 16)
                | (static_cast<uint32_t>(static_cast<uint8_t>(s_a[r0 + 3][k_off + 16])) << 24);
            const v2i32_t va = {static_cast<int>(a0), static_cast<int>(a1)};

            const uint32_t w = valid ? s_b[sb_c][kt * 4 + grp] : 0u;
            const v2i32_t vb = {unpack_lo_nibbles_s8x4(w), unpack_hi_nibbles_s8x4(w)};

            acc = __ivcorex_matrix_mad_i32x4_i8x8(va, vb, acc);
        }
        __syncthreads();
    }

    if (valid) {
        const float ws = 18.0f * expert_w_scale[col];
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int m = q * 4 + grp;
            if (m < mrows) {
                const float scale = input_scale[row0 + m] * ws;
                out[static_cast<long long>(row0 + m) * n + col] =
                    store_from_float<T>(static_cast<float>(acc[q]) * scale);
            }
        }
    }
}

template <typename T>
__global__ void w4a8_tn_tcu_tiled_kernel(T *__restrict__ out,
                                         const int8_t *__restrict__ input,
                                         const int8_t *__restrict__ weight,
                                         const float *__restrict__ input_scale,
                                         const float *__restrict__ weight_scale,
                                         const W4A8TileDesc *__restrict__ tiles,
                                         int num_tiles,
                                         int n,
                                         int k,
                                         int k_packed) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_tiles) {
        return;
    }
    const W4A8TileDesc tile = tiles[tile_idx];
    const int8_t *expert_weight = weight + static_cast<long long>(tile.expert) * n * k_packed;
    const float *expert_w_scale = weight_scale + static_cast<long long>(tile.expert) * n;
    w4a8_tcu_compute_tile<T>(out, input, expert_weight, input_scale, expert_w_scale,
                             tile.row0, tile.rows, n, k, k_packed);
}

template <typename T>
__global__ void w4a8_tn_tcu_single_kernel(T *__restrict__ out,
                                          const int8_t *__restrict__ input,
                                          const int8_t *__restrict__ weight,
                                          const float *__restrict__ input_scale,
                                          const float *__restrict__ weight_scale,
                                          int row_base,
                                          int total_rows,
                                          int n,
                                          int k,
                                          int k_packed) {
    const int row0 = row_base + static_cast<int>(blockIdx.y) * kW4A8TcuTileM;
    const int mrows = min(kW4A8TcuTileM, row_base + total_rows - row0);
    if (mrows <= 0) {
        return;
    }
    w4a8_tcu_compute_tile<T>(out, input, weight, input_scale, weight_scale,
                             row0, mrows, n, k, k_packed);
}

template <typename T, int MRows>
__device__ __forceinline__ void w4a8_dp4a_smem_fixed(T *__restrict__ out,
                                                     const int8_t *__restrict__ input,
                                                     const int8_t *__restrict__ expert_weight,
                                                     const float *__restrict__ input_scale,
                                                     const float *__restrict__ expert_w_scale,
                                                     int row0,
                                                     int col_base,
                                                     int n,
                                                     int k,
                                                     int k_packed,
                                                     int lane) {
    // Shared tile holds MRows x 1024 int8 activations = MRows x 64 uint4 (max 4 KiB).
    __shared__ uint4 s_a[kW4A8TileRows][64];

    const int tid = static_cast<int>(threadIdx.x);
    const int load_m = tid >> 6;      // 0..3
    const int load_v = tid & 63;      // 0..63 (each uint4 = 16 bytes -> 1024 bytes/row)
    const int words = k_packed >> 2;  // packed uint32 count = k / 8

    int acc[kW4A8ColsPerWarp][MRows];
#pragma unroll
    for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
#pragma unroll
        for (int m = 0; m < MRows; ++m) {
            acc[c][m] = 0;
        }
    }

    const uint32_t *w_ptr[kW4A8ColsPerWarp];
    bool col_valid[kW4A8ColsPerWarp];
#pragma unroll
    for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
        const int col = col_base + c;
        col_valid[c] = (col < n);
        w_ptr[c] = col_valid[c]
            ? reinterpret_cast<const uint32_t *>(expert_weight + static_cast<long long>(col) * k_packed)
            : nullptr;
    }

    // Tile K by 1024 elements (128 packed uint32 words = 32 lanes * 4 words).
    for (int wi_base = 0; wi_base < words; wi_base += 128) {
        const int k_base = wi_base * 8;
        if (load_m < MRows) {
            if (k_base + load_v * 16 + 16 <= k) {
                s_a[load_m][load_v] = *reinterpret_cast<const uint4 *>(
                    input + static_cast<long long>(row0 + load_m) * k + k_base + load_v * 16);
            } else {
                s_a[load_m][load_v] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        const int wi = wi_base + lane * 4;
        if (wi < words) {
            if constexpr (MRows == 1) {
                const uint4 alo = s_a[0][lane * 2];
                const uint4 ahi = s_a[0][lane * 2 + 1];
#pragma unroll
                for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
                    if (col_valid[c]) {
                        const uint4 w4 = *reinterpret_cast<const uint4 *>(w_ptr[c] + wi);
                        int sum = acc[c][0];
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.x), static_cast<int>(alo.x), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.x), static_cast<int>(ahi.x), sum);
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.y), static_cast<int>(alo.y), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.y), static_cast<int>(ahi.y), sum);
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.z), static_cast<int>(alo.z), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.z), static_cast<int>(ahi.z), sum);
                        sum = __dp4a(unpack_lo_nibbles_s8x4(w4.w), static_cast<int>(alo.w), sum);
                        sum = __dp4a(unpack_hi_nibbles_s8x4(w4.w), static_cast<int>(ahi.w), sum);
                        acc[c][0] = sum;
                    }
                }
            } else {
#pragma unroll
                for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
                    if (col_valid[c]) {
                        const uint4 w4 = *reinterpret_cast<const uint4 *>(w_ptr[c] + wi);
                        const int wlo0 = unpack_lo_nibbles_s8x4(w4.x);
                        const int whi0 = unpack_hi_nibbles_s8x4(w4.x);
                        const int wlo1 = unpack_lo_nibbles_s8x4(w4.y);
                        const int whi1 = unpack_hi_nibbles_s8x4(w4.y);
                        const int wlo2 = unpack_lo_nibbles_s8x4(w4.z);
                        const int whi2 = unpack_hi_nibbles_s8x4(w4.z);
                        const int wlo3 = unpack_lo_nibbles_s8x4(w4.w);
                        const int whi3 = unpack_hi_nibbles_s8x4(w4.w);
#pragma unroll
                        for (int m = 0; m < MRows; ++m) {
                            const uint4 alo = s_a[m][lane * 2];
                            const uint4 ahi = s_a[m][lane * 2 + 1];
                            int sum = acc[c][m];
                            sum = __dp4a(wlo0, static_cast<int>(alo.x), sum);
                            sum = __dp4a(whi0, static_cast<int>(ahi.x), sum);
                            sum = __dp4a(wlo1, static_cast<int>(alo.y), sum);
                            sum = __dp4a(whi1, static_cast<int>(ahi.y), sum);
                            sum = __dp4a(wlo2, static_cast<int>(alo.z), sum);
                            sum = __dp4a(whi2, static_cast<int>(ahi.z), sum);
                            sum = __dp4a(wlo3, static_cast<int>(alo.w), sum);
                            sum = __dp4a(whi3, static_cast<int>(ahi.w), sum);
                            acc[c][m] = sum;
                        }
                    }
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int c = 0; c < kW4A8ColsPerWarp; ++c) {
        if (!col_valid[c]) {
            continue;
        }
        const int col = col_base + c;
        const float w_scale = expert_w_scale[col];
#pragma unroll
        for (int m = 0; m < MRows; ++m) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc[c][m] += __shfl_down_sync(0xFFFFFFFFu, acc[c][m], off, 32);
            }
            if (lane == 0) {
                const float scale = 18.0f * input_scale[row0 + m] * w_scale;
                out[static_cast<long long>(row0 + m) * n + col] =
                    store_from_float<T>(static_cast<float>(acc[c][m]) * scale);
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ void w4a8_dp4a_dispatch_rows(T *__restrict__ out,
                                                        const int8_t *__restrict__ input,
                                                        const int8_t *__restrict__ expert_weight,
                                                        const float *__restrict__ input_scale,
                                                        const float *__restrict__ expert_w_scale,
                                                        int row0,
                                                        int mrows,
                                                        int col_base,
                                                        int n,
                                                        int k,
                                                        int k_packed,
                                                        int lane) {
    switch (mrows) {
    case 1:
        w4a8_dp4a_smem_fixed<T, 1>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    case 2:
        w4a8_dp4a_smem_fixed<T, 2>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    case 3:
        w4a8_dp4a_smem_fixed<T, 3>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    default:
        w4a8_dp4a_smem_fixed<T, kW4A8TileRows>(out, input, expert_weight, input_scale, expert_w_scale, row0, col_base, n, k, k_packed, lane);
        return;
    }
}

template <typename T>
__global__ void w4a8_tn_dp4a_tiled_kernel(T *__restrict__ out,
                                          const int8_t *__restrict__ input,
                                          const int8_t *__restrict__ weight,
                                          const float *__restrict__ input_scale,
                                          const float *__restrict__ weight_scale,
                                          const W4A8TileDesc *__restrict__ tiles,
                                          int num_tiles,
                                          int n,
                                          int k,
                                          int k_packed) {
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= num_tiles) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col_base = static_cast<int>(blockIdx.x) * kW4A8BlockN + warp * kW4A8ColsPerWarp;

    const W4A8TileDesc tile = tiles[tile_idx];
    const int expert = tile.expert;
    const int row0 = tile.row0;
    const int mrows = tile.rows;

    const int8_t *expert_weight = weight + static_cast<long long>(expert) * n * k_packed;
    const float *expert_w_scale = weight_scale + static_cast<long long>(expert) * n;

    w4a8_dp4a_dispatch_rows<T>(out, input, expert_weight, input_scale, expert_w_scale, row0, mrows, col_base, n, k, k_packed, lane);
}

// Single-expert direct DP4A kernel (avoids any H2D tile upload when 1 expert is active).
template <typename T>
__global__ void w4a8_tn_dp4a_single_kernel(T *__restrict__ out,
                                           const int8_t *__restrict__ input,
                                           const int8_t *__restrict__ weight,
                                           const float *__restrict__ input_scale,
                                           const float *__restrict__ weight_scale,
                                           int row_base,
                                           int total_rows,
                                           int n,
                                           int k,
                                           int k_packed) {
    const int row0 = row_base + static_cast<int>(blockIdx.y) * kW4A8TileRows;
    const int mrows = min(kW4A8TileRows, row_base + total_rows - row0);
    if (mrows <= 0) {
        return;
    }
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int col_base = static_cast<int>(blockIdx.x) * kW4A8BlockN + warp * kW4A8ColsPerWarp;

    w4a8_dp4a_dispatch_rows<T>(out, input, weight, input_scale, weight_scale, row0, mrows, col_base, n, k, k_packed, lane);
}

} // namespace
