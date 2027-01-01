#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdint>
#include <cstdio>
// One wave per intermediate channel. Read only the 8 routed experts per token.
using B=__hip_bfloat16;
__device__ inline float sum64(float v){
    #pragma unroll
    for(int dx=32;dx;dx/=2)v+=__shfl_down(v,dx,64);
    return v;
}
template<int H,int I>
__global__ void gate_up(const B* __restrict__ x,const B* __restrict__ w,const int* __restrict__ ids,B* __restrict__ tmp){
    const int lane=threadIdx.x%64;
    const int j=blockIdx.x*(blockDim.x/64)+threadIdx.x/64,p=blockIdx.y;
    const int e=ids[p];
    if(unsigned(e)>=128)return;
    const B* a=x+(p/8)*H;
    const B* b=w+(e*(2*I)+j)*H;
    float g=0,u=0;
    #pragma unroll
    for(int i=lane*8;i<H;i+=512){
        uint4 A=*reinterpret_cast<const uint4*>(a+i);
        uint4 G=*reinterpret_cast<const uint4*>(b+i);
        uint4 U=*reinterpret_cast<const uint4*>(b+i+I*H);
        #pragma unroll
        for(int k=0;k<8;k++){
            const float v=float(reinterpret_cast<B*>(&A)[k]);
            g=fmaf(v,float(reinterpret_cast<B*>(&G)[k]),g);
            u=fmaf(v,float(reinterpret_cast<B*>(&U)[k]),u);
        }
    }
    g=sum64(g);u=sum64(u);
    if(lane==0) tmp[p*I+j]=B(g/(1.f+__expf(-g))*u);
}
// Eight subgroups of eight lanes. Apply each score in FP32 before reducing.
template<int H,int I>
__global__ void down_mix(const B* __restrict__ a,const B* __restrict__ w,const int* __restrict__ ids,
                         const float* __restrict__ s,B* __restrict__ y){
    const int lane=threadIdx.x%64,row=blockIdx.x*(blockDim.x/64)+threadIdx.x/64;
    const int p=blockIdx.y*8+lane/8;
    const int e=ids[p];
    float v=0;
    if(unsigned(e)<128){
        const B* z=w+(e*H+row)*I;
        #pragma unroll
        for(int i=(lane%8)*4;i<I;i+=32){
            uint2 A=*reinterpret_cast<const uint2*>(a+p*I+i);
            uint2 D=*reinterpret_cast<const uint2*>(z+i);
            #pragma unroll
            for(int j=0;j<4;j++)
                v=fmaf(float(reinterpret_cast<B*>(&A)[j]),float(reinterpret_cast<B*>(&D)[j]),v);
        }
        v*=s[p];
    }
    v=sum64(v);
    if(lane==0)y[blockIdx.y*H+row]=B(v);
}
template<int H,int I>
void dispatch(hipStream_t st,int t,const B*x,const B*w1,const B*w2,const float*s,const int*ids,B*a,B*y){
    constexpr int waves=H==2048?2:4;
    gate_up<H,I><<<dim3(I/waves,t*8),waves*64,0,st>>>(x,w1,ids,a);
    down_mix<H,I><<<dim3(H/waves,t),waves*64,0,st>>>(a,w2,ids,s,y);
}
extern "C" int bw_experts(hipStream_t st,int t,int h,const B*x,const B*w1,const B*w2,const float*s,const int*ids,B*a,B*y){
    if(h==2048)dispatch<2048,96>(st,t,x,w1,w2,s,ids,a,y);
    else if(h==4096)dispatch<4096,192>(st,t,x,w1,w2,s,ids,a,y);
    else return -1;
    return int(hipGetLastError());
}
