#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
namespace {
using B = __hip_bfloat16;
struct alignas(16) Pack8 { B a[8]; };
template <int L>
__global__ void dt4(const Pack8 *__restrict__ x, const Pack8 *__restrict__ w, B *__restrict__ y) {
    const int i = blockIdx.x*blockDim.x+threadIdx.x, ch = i/L, lane = i%L;
    float dot[4] = {};
    #pragma unroll
    for(int k=lane; k<16; k+=L) {
        const Pack8 v = w[ch*16+k];
        #pragma unroll
        for(int r=0; r<4; ++r) {
            const Pack8 u = x[r*20+k];
            #pragma unroll
            for(int j=0; j<8; ++j) dot[r] += float(v.a[j])*float(u.a[j]);
        }
    }
    #pragma unroll
    for(int r=0; r<4; ++r) {
        #pragma unroll
        for(int d=L/2;d;d/=2) dot[r] += __shfl_down(dot[r],d,L);
        if(!lane) y[r*4096+ch] = B(dot[r]);
    }
    return;
}
}
extern "C" int bw_dt4(hipStream_t st, const Pack8 *x, const Pack8 *w, B *y, int) {
    dt4<8><<<128, 256, 0, st>>>(x, w, y);
    return hipGetLastError();
}
