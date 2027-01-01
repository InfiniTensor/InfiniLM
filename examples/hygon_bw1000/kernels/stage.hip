#include <hip/hip_runtime.h>
#include <cstdint>
namespace {
struct Meta{
  const unsigned char *src[6];
  unsigned char *dst[6];
  int bytes[6];
};
__global__ void prepare(Meta m,const int *in,int *out,int rows,int p,int stride) {
    int j=blockIdx.x;
    int k=threadIdx.x;
    if(j<6) {
        for(;k<m.bytes[j];k+=blockDim.x)m.dst[j][k]=m.src[j][k];
    } else {
        for(;k<rows*stride;k+=blockDim.x) out[k]=(k%stride<p)?in[(k/stride)*p+k%stride]:0;
    }
}
}
extern "C" int bw_stage(hipStream_t s,const unsigned char **src,unsigned char **dst,const int *bytes,
                        const int *in,int *out,int rows,int p,int stride) {
    Meta m{};
    for(int j=0;j<6;++j){m.src[j]=src[j];m.dst[j]=dst[j];m.bytes[j]=bytes[j];}
    prepare<<<7,256,0,s>>>(m,in,out,rows,p,stride);
    return int(hipGetLastError());
}

#include <hip/hip_bf16.h>
using BF=__hip_bfloat16;
// 28 Q, 4 K, 4 V heads, 128 channels per head. A wave owns one head.
template<class Id,class Trig>
__global__ void rotate_cache(const BF* x,const Id* pos,const Trig* cs,const int64_t* slots,
                             BF* q,BF* k,BF* v) {
    const int r=blockIdx.y,h=blockIdx.x,i=threadIdx.x;
    const BF* a=x+(r*36+h)*128;
    if(h>=28 && slots[r]<0)return;
    if(h>=32){
        BF* dest=v+(slots[r]*4+h-32)*128;
        dest[i]=a[i]; dest[i+64]=a[i+64];
        return;
    }
    BF* dest=h<28 ? q+(r*28+h)*128 : k+(slots[r]*4+h-28)*128;
    const auto row=cs+pos[r]*128;
    float left=float(a[i]),right=float(a[i+64]),co=float(row[i]),si=float(row[i+64]);
    dest[i]=BF(left*co-right*si);dest[i+64]=BF(right*co+left*si);
}
extern "C" int bw_vrot(hipStream_t s,int n,int wide,int fp32,BF*x,void*pos,void*cs,int64_t*slots,
                       BF*q,BF*k,BF*v) {
    #define RUN(I,C) rotate_cache<I,C><<<dim3(36,n),64,0,s>>>(x,(I*)pos,(C*)cs,slots,q,k,v)
    if(wide){if(fp32)RUN(int64_t,float);else RUN(int64_t,BF);}
    else {if(fp32)RUN(int,float);else RUN(int,BF);}
    #undef RUN
    return hipGetLastError();
}
__global__ void gather_last(int d,const BF* x,const int* offsets,BF* y) {
    int r=blockIdx.x;
    for(int j=threadIdx.x;j<d;j+=blockDim.x)y[r*d+j]=x[(offsets[r+1]-1)*d+j];
}
extern "C" int bw_last(hipStream_t s,int b,int d,BF*x,int*offsets,BF*y){
    gather_last<<<b,256,0,s>>>(d,x,offsets,y);
    return hipGetLastError();
}
