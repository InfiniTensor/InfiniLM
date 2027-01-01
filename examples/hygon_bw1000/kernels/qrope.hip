#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
using BF=__hip_bfloat16;
// One wave per head. Preserve the intermediate BF16 after RMS normalization.
template<class Id, class Trig>
__global__ void qkn(const BF* x, const BF* wq, const BF* wk, const Id* pos, const Trig* cs,
                    BF* q, BF* k, int nq, int nk, float eps) {
 int h=blockIdx.x, r=blockIdx.y, i=threadIdx.x;
 auto a=x+(r*(nq+2*nk)+h)*128;
 auto w=h<nq?wq:wk;
 auto y=h<nq?q+(r*nq+h)*128:k+(r*nk+h-nq)*128;
 auto u=cs+int(pos[r])*128;
 float l=float(a[i]),v=float(a[i+64]);
 float norm=l*l+v*v;
 #pragma unroll
 for(int d=32;d;d>>=1) norm+=__shfl_xor(norm,d,64);
 float scale=rsqrtf(norm*(1.f/128)+eps);
 float p=float(BF((l*scale)*float(w[i]))),s=float(BF((v*scale)*float(w[i+64])));
 float co=float(u[i]),si=float(u[i+64]);
 y[i]=BF(p*co-s*si); y[i+64]=BF(s*co+p*si);
}
extern "C" int bw_qk(hipStream_t st,int n,int nq,int nk,int it,int ft,float eps,
                     BF*x,BF*wq,BF*wk,void*pos,void*cs,BF*q,BF*k) {
 #define RUN(I,C) qkn<I,C><<<dim3(nq+nk,n),64,0,st>>>(x,wq,wk,(I*)pos,(C*)cs,q,k,nq,nk,eps)
 if(it){if(ft)RUN(int64_t,float);else RUN(int64_t,BF);}
 else {if(ft)RUN(int32_t,float);else RUN(int32_t,BF);}
 return hipGetLastError();
}
