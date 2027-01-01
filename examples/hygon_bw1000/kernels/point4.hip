#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
using BF = __hip_bfloat16;
struct alignas(16) Vec { BF v[8]; };
__global__ void bias4(Vec* data,const Vec* bias,int count){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=count)return;
    Vec x=data[i],y=bias[i%576];
    #pragma unroll
    for(int j=0;j<8;++j)x.v[j]=BF(float(x.v[j])+float(y.v[j]));
    data[i]=x;
    return;
}
extern "C" int bw_bias4(hipStream_t s,int rows,Vec* out,const Vec* bias){
    if((reinterpret_cast<uintptr_t>(out)|reinterpret_cast<uintptr_t>(bias))&15)return 1;
    int n=rows*576;
    bias4<<<(n+255)/256,256,0,s>>>(out,bias,n);
    return hipGetLastError();
}
// Stable maximum with the first column winning ties, also for NaN.
__device__ __forceinline__ void merge(float &v,int &k,float u,int j){
    bool pick=(isnan(u)&&!isnan(v)) || u>v || (j<k && (u==v || (isnan(u)&&isnan(v))));
    if(pick){v=u;k=j;}
    return;
}
__device__ __forceinline__ void wave(float& v, int& k){
    #pragma unroll
    for(int d=32;d;d/=2){
        float u=__shfl_down(v,d,64);
        int j=__shfl_down(k,d,64);
        merge(v,k,u,j);
    }
    return;
}
struct Pair {float v; int k;};
template<class T>
__global__ __launch_bounds__(256) void max4(int cols,const T* data,Pair* partial){
    __shared__ float vals[4];
    __shared__ int ids[4];
    int tid=threadIdx.x;
    auto src=data+(blockIdx.x/64)*cols;
    float v=-INFINITY;int k=cols;
    #pragma unroll 4
    for(int i=tid+(blockIdx.x%64)*256;i<cols;i+=64*256)merge(v,k,float(src[i]),i);
    wave(v,k);
    if(!(tid%64)){vals[tid/64]=v;ids[tid/64]=k;}
    __syncthreads();
    if(tid<64){
        v=tid<4?vals[tid]:-INFINITY;k=tid<4?ids[tid]:cols;
        wave(v,k);
        if(!tid)partial[blockIdx.x]=Pair{v,k};
    }
    return;
}
__global__ void last4(const Pair* partial,int64_t* dest){
    auto a=partial[blockIdx.x*64+threadIdx.x];
    wave(a.v,a.k);
    if(!threadIdx.x)dest[blockIdx.x]=a.k;
    return;
}
extern "C" int bw_greedy4(hipStream_t s,int rows,int cols,bool fp32,const void* data,int64_t* dest,Pair* tmp){
    if(fp32)max4<<<rows*64,256,0,s>>>(cols,(const float*)data,tmp);
    else max4<<<rows*64,256,0,s>>>(cols,(const BF*)data,tmp);
    if(auto err=hipGetLastError())return err;
    last4<<<rows,64,0,s>>>(tmp,dest);
    return hipGetLastError();
}
