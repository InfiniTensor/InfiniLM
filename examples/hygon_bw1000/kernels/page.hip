#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
namespace {
struct Mapping{
    const int *logical;
    int *physical;
    int rows,cols,ratio,device;
    int *offsets;
};
thread_local Mapping active{};
__global__ void expand_table(const int *x,int *y,int n,int r){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n)y[k]=x[k/r]*r+k%r;
}
}
extern "C" void bw_clear(){active={};}
extern "C" int bw_expand(hipStream_t st,int device,int *logical,int *physical,int rows,int cols,int ratio){
    const int n=rows*cols*ratio;
    if(!n || (ratio!=2 && ratio!=4 && ratio!=8))return 1;
    expand_table<<<(n+255)/256,256,0,st>>>(logical,physical,n,ratio);
    active={logical,physical,rows,cols,ratio,device};
    return int(hipGetLastError());
}
extern "C" int *bw_lookup(const void *logical,int device,int rows,int cols,int ratio){
    if(!active.physical || active.logical!=logical || active.device!=device ||
       active.rows!=rows || active.cols!=cols || active.ratio!=ratio)return nullptr;
    static thread_local int seen[9]={};
    if(seen[ratio]++==0)fprintf(stderr,"BW_PAGES shared ratio=%d rows=%d bcols=%d\n",ratio,rows,cols);
    return active.physical;
}

namespace {
__global__ void expand4(const int* x,int* y,int n,int r,int rows){
    int k=blockIdx.x*blockDim.x+threadIdx.x;
    if(k<n)y[k]=x[k/r]*r+k%r;
    if(k<=rows)y[n+k]=k;
    return;
}
}
extern "C" int bw_expand4(hipStream_t st,int device,int *logical,int *physical,int rows,int cols,int ratio){
    const int n=rows*cols*ratio;
    if(!n || (ratio!=2 && ratio!=4 && ratio!=8))return 1;
    expand4<<<(n+255)/256,256,0,st>>>(logical,physical,n,ratio,rows);
    active={logical,physical,rows,cols,ratio,device,physical+n};
    return int(hipGetLastError());
}
extern "C" int* bw_cu4(const int* physical,int rows) {
    return active.physical==physical && active.rows==rows?active.offsets:nullptr;
}
