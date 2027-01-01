#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
using BF=__hip_bfloat16;
// 8 Q, 8 K, 8 V heads, 128 channels per head. A wave owns one head.
template<class Id,class Trig>
__global__ void rotate_cache(const BF* x,const Id* pos,const Trig* cs,const int64_t* slots,
                             BF* q,BF* k,BF* v) {
    const int r=blockIdx.y,h=blockIdx.x,i=threadIdx.x;
    const BF* a=x+(r*24+h)*128;
    if(h>=8 && slots[r]<0)return;
    if(h>=16){
        BF* dest=v+(slots[r]*8+h-16)*128;
        dest[i]=a[i]; dest[i+64]=a[i+64];
        return;
    }
    BF* dest=h<8 ? q+(r*8+h)*128 : k+(slots[r]*8+h-8)*128;
    const auto row=cs+pos[r]*128;
    float left=float(a[i]),right=float(a[i+64]),co=float(row[i]),si=float(row[i+64]);
    dest[i]=BF(left*co-right*si);dest[i+64]=BF(right*co+left*si);
}
extern "C" int bw_frot7(hipStream_t s,int n,int wide,int fp32,BF*x,void*pos,void*cs,int64_t*slots,
                       BF*q,BF*k,BF*v) {
    #define RUN(I,C) rotate_cache<I,C><<<dim3(24,n),64,0,s>>>(x,(I*)pos,(C*)cs,slots,q,k,v)
    if(wide){if(fp32)RUN(int64_t,float);else RUN(int64_t,BF);}
    else {if(fp32)RUN(int,float);else RUN(int,BF);}
    #undef RUN
    return hipGetLastError();
}
