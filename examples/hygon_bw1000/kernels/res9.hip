#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
using B9=__hip_bfloat16;
template<typename T>
__global__ void add_and_cast(const T* __restrict__ s,const B9* __restrict__ x,float* __restrict__ acc,B9* __restrict__ low){
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float a=float(s[i])+float(x[i]);
    acc[i]=a;
    low[i]=B9(a);
}
extern "C" int bw_res9(hipStream_t st,int first,int n,void* s,void* x,void* y,void* low){
    if(n<1 || n%256 || !s || !x || !y || !low)return 1;
    if(first)add_and_cast<<<n/256,256,0,st>>>((B9*)s,(B9*)x,(float*)y,(B9*)low);
    else add_and_cast<<<n/256,256,0,st>>>((float*)s,(B9*)x,(float*)y,(B9*)low);
    return int(hipGetLastError());
}
