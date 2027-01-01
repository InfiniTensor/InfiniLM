// Decode only. Preserve the fp32 residual across layers and round the mixer
// input before its sum of squares. One 256-thread block owns each row.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
namespace {
using B = __hip_bfloat16;
struct alignas(16) B8 { B v[8]; };
struct alignas(16) F8 { float v[8]; };

template <typename Skip>
__global__ void add_norm(const Skip *__restrict__ prev,
                         const B8 *__restrict__ delta,
                         const B8 *__restrict__ weight,
                         F8 *__restrict__ result, B8 *__restrict__ normalized, float eps) {
    __shared__ float partial[4];
    const int t = threadIdx.x, i = blockIdx.x * 256 + t;
    const Skip s = prev[i];
    const B8 x = delta[i], w = weight[t];
    B8 u;
    F8 y;
    float q = 0;
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        y.v[j] = float(s.v[j]) + float(x.v[j]);
        u.v[j] = B(y.v[j]);
        float a = float(u.v[j]);
        q += a * a;
    }
    result[i] = y;
    #pragma unroll
    for (int d = 32; d; d >>= 1) q += __shfl_down(q, d, 64);
    if (!(t & 63)) partial[t / 64] = q;
    __syncthreads();
    float sum = (partial[0] + partial[1]) + (partial[2] + partial[3]);
    float scale = rsqrtf(sum * (1.f / 2048.f) + eps);
    #pragma unroll
    for (int j = 0; j < 8; ++j)
        u.v[j] = B(float(B(float(u.v[j]) * scale)) * float(w.v[j]));
    normalized[i] = u;
    return;
}
}
extern "C" int bw_add_norm(hipStream_t stream, int first, int rows, const void *prev,
                           const B8 *delta, const B8 *weight, F8 *result, B8 *normalized, float eps) {
    if (rows < 1 || rows > 16 || !(eps > 0) || !prev || !delta || !weight || !result || !normalized) return 1;
    if (first) add_norm<<<rows, 256, 0, stream>>>(static_cast<const B8 *>(prev), delta, weight, result, normalized, eps);
    else add_norm<<<rows, 256, 0, stream>>>(static_cast<const F8 *>(prev), delta, weight, result, normalized, eps);
    return int(hipGetLastError());
}
