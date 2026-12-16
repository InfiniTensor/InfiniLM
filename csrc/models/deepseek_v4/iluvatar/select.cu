#include <cstdint>
#include <cuda_runtime.h>

// Each block selects a row of 512 from at most 2048 valid float scores.
// Descend the radix histogram to identify the boundary, then use a
// block-wide exclusive scan to break threshold ties in source index order.
namespace {
constexpr int NT = 256;
__device__ __forceinline__ int scan(int x, int *buf) {
    const int t = threadIdx.x;
    const int lane = t % 32;
    int s = x;
#pragma unroll
    for (int j = 1; j < 32; j *= 2) {
        int y = __shfl_up_sync(0xffffffffu, s, j, 32);
        if (lane >= j)
            s += y;
    }
    if (lane == 31)
        buf[t / 32] = s;
    __syncthreads();
    int off = 0;
#pragma unroll
    for (int i = 0; i < NT / 32; i++)
        if (i < t / 32)
            off += buf[i];
    __syncthreads();
    return s + off - x;
}
__global__ void select512(const float *scores, const long long *pos, int *ids, int width) {
    const int t = threadIdx.x, row = blockIdx.x;
    const int n = min(2048, int((pos[width ? row : 0] + 1) / 4));
    ids += row * 512;
    if (n <= 512) {
        ids[t] = t;
        ids[t + 256] = t + 256;
        return;
    }
    unsigned vals[8];
#pragma unroll
    for (int i = 0; i < 8; i++) {
        int j = i * NT + t;
        unsigned u = __float_as_uint(scores[row * 2048 + j]);
        vals[i] = j < n ? (u ^ (u >> 31 ? 0xffffffffu : 0x80000000u)) : 0;
    }
    __shared__ int bins[256], buf[8], next, left;
    unsigned prefix = 0, mask = 0;
    int need = 512;
#pragma unroll
    for (int sh = 24; sh >= 0; sh -= 8) {
        bins[t] = 0;
        __syncthreads();
#pragma unroll
        for (int i = 0; i < 8; i++) {
            if ((vals[i] & mask) == prefix)
                atomicAdd(&bins[255 - ((vals[i] >> sh) & 255)], 1);
        }
        __syncthreads();
        int v = bins[t];
        int before = scan(v, buf);
        if (before < need && need <= before + v) {
            next = 255 - t;
            left = need - before;
        }
        __syncthreads();
        prefix |= unsigned(next) << sh;
        need = left;
        mask |= 255u << sh;
    }
    int gt = 0, eq = 0;
#pragma unroll
    for (int i = 0; i < 8; i++) {
        gt += vals[i] > prefix;
        eq += vals[i] == prefix;
    }
    int a = scan(gt, buf), b = scan(eq, buf);
#pragma unroll
    for (int i = 0; i < 8; i++) {
        if (vals[i] > prefix)
            ids[a++] = i * NT + t;
        if (vals[i] == prefix && b < need)
            ids[512 - need + b++] = i * NT + t;
    }
}
} // namespace
extern "C" int dsv4_select(const float *scores, const long long *pos, int *ids, int rows, int width,
                           cudaStream_t stream) {
    select512<<<rows, NT, 0, stream>>>(scores, pos, ids, width);
    return cudaGetLastError();
}
