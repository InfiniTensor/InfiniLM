#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
using BF=__hip_bfloat16;
struct alignas(16) Pack { BF a[8]; };
__global__ void swiglu_pad(const Pack* __restrict__ x,Pack* __restrict__ y,int m){
  int j=blockIdx.x*blockDim.x+threadIdx.x;
  if(j>=464*m)return;
  int row=j/464,col=j%464;
  Pack z;
  if(col<462){
    Pack g=x[row*924+col],u=x[row*924+462+col];
    #pragma unroll
    for(int i=0;i<8;i++){
      float v=float(g.a[i]);
      float sig=__frcp_rn(__fadd_rn(1.f,__expf(-v))); z.a[i]=BF(__fmul_rn(__fmul_rn(v,sig),float(u.a[i])));
    }
  }else{
    #pragma unroll
    for(int i=0;i<8;i++)z.a[i]=BF(0.f);
  }
  y[j]=z;
}
extern "C" int bw_pad5(hipStream_t st,const Pack*x,Pack*y,int m){
  if(m<=0 || m>65536 || ((uintptr_t(x)|uintptr_t(y))&15))return -1;
  swiglu_pad<<<(m*464+255)/256,256,0,st>>>(x,y,m);
  return hipGetLastError();
}
__global__ void reference(const BF* x,BF* y){
    int j=blockIdx.x*256+threadIdx.x;
    if(j>=3696)return;
    int i=blockIdx.y*7392+j;
    float gate=float(x[i]),up=float(x[i+3696]);
    const float sig=__frcp_rn(__fadd_rn(1.0f,__expf(-gate)));
    y[blockIdx.y*3696+j]=BF(__fmul_rn(__fmul_rn(gate,sig),up));
}
extern "C" int bw_reference(hipStream_t s,const BF*x,BF*y,int m){
    reference<<<dim3(15,m),256,0,s>>>(x,y);
    return hipGetLastError();
}
