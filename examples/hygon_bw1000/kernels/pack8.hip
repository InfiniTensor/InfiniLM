// TP8 Qwen3-30B, BF16. Store the two 16x16 MMAC fragments of each
// weight tile in wave order. The original weights remain available to prefill.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <cstdio>
using BF=__hip_bfloat16;
using I2=int __attribute__((ext_vector_type(2)));
using F4=float __attribute__((ext_vector_type(4)));
__device__ __forceinline__ F4 dot32(uint4 a,uint4 b,F4 c) {
    c=__builtin_amdgcn_mmac_f32_16x16x16bf16((I2){int(a.x),int(a.y)},(I2){int(b.x),int(b.y)},c);
    return __builtin_amdgcn_mmac_f32_16x16x16bf16((I2){int(a.z),int(a.w)},(I2){int(b.z),int(b.w)},c);
}
template<int N,int K>
__global__ void reorder(const uint4* __restrict__ a,uint4* __restrict__ dest) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    constexpr int S=K/32;
    int tile=i/64;
    int row=tile/S*16+(i%16);
    dest[i]=a[row*(K/8)+tile%S*4+(i%64)/16];
}
extern "C" int bw_pack(hipStream_t st,uint4* w1,uint4* w2,uint4* up,uint4* down) {
    reorder<192,2048><<<128*192*2048/8/256,256,0,st>>>(w1,up);
    reorder<2048,96><<<128*2048*96/8/256,256,0,st>>>(w2,down);
    return hipGetLastError();
}
// Each expert appears at most once per token, so B <= 16 needs one tile per
// active expert. Read vLLM's sorted route ids, never a host histogram.
template<int UNROLL>
__global__ __launch_bounds__(64) void gate(const uint4* __restrict__ x,const uint4* __restrict__ w,
                const int* __restrict__ sorted,const int* __restrict__ ex,const int* __restrict__ count,
                int pairs,BF* __restrict__ act) {
    int group=blockIdx.x/6,row=threadIdx.x%16,kg=threadIdx.x/16;
    if(group*16>=*count)return;
    int expert=ex[group],feature=blockIdx.x%6;
    const int* ids=sorted+group*16;
    int me=ids[row];
    int tx=me<pairs?me/8:0;
    const uint4* weights=w+(expert*12+feature)*64*64+threadIdx.x;
    F4 a={0,0,0,0},b={0,0,0,0};
    #pragma unroll UNROLL
    for(int i=0;i<64;++i) {
        uint4 g=weights[i*64], u=weights[(6*64+i)*64];
        uint4 v=x[tx*256+i*4+kg];
        a=dot32(g,v,a); b=dot32(u,v,b);
    }
    #pragma unroll
    for(int t=0;t<4;t++){
        int p=ids[t*4+kg];
        if(p<pairs)act[p*96+feature*16+row]=BF(a[t]/(1.f+expf(-a[t]))*b[t]);
    }
}
template<int TILES>
__global__ __launch_bounds__(64) void down(const uint4* __restrict__ x,const uint4* __restrict__ w,
                const int* __restrict__ sorted,const int* __restrict__ ex,const int* __restrict__ count,
                const float* __restrict__ s,int pairs,float* __restrict__ dest) {
    constexpr int F=128/TILES;
    int group=blockIdx.x/F,row=threadIdx.x%16,kg=threadIdx.x/16;
    if(group*16>=*count)return;
    int expert=ex[group],feature=blockIdx.x%F;
    const int* ids=sorted+group*16;
    int me=ids[row];
    int tx=me<pairs?me:0;
    uint4 v[3];
    #pragma unroll
    for(int i=0;i<3;i++)v[i]=x[tx*12+i*4+kg];
    #pragma unroll
    for(int t=0;t<TILES;t++){
        int f=feature*TILES+t;
        const uint4* weights=w+(expert*128+f)*3*64+threadIdx.x;
        F4 a={0,0,0,0};
        #pragma unroll
        for(int i=0;i<3;i++)a=dot32(weights[i*64],v[i],a);
        #pragma unroll
        for(int r=0;r<4;r++){
            int p=ids[r*4+kg];
            if(p<pairs)dest[p*2048+f*16+row]=a[r]*s[p];
        }
    }
}
template<int UNROLL>
__global__ __launch_bounds__(64) void gate6(const uint4* __restrict__ x,const uint4* __restrict__ w,
                const int* __restrict__ sorted,const int* __restrict__ ex,const int* __restrict__ count,
                int pairs,BF* __restrict__ act) {
    int group=blockIdx.x/6,row=threadIdx.x%16,kg=threadIdx.x/16;
    if(group*16>=*count)return;
    int expert=ex[group],feature=blockIdx.x%6;
    const int* ids=sorted+group*16;
    int me=ids[row];
    int tx=me<pairs?me/8:0;
    const uint4* weights=w+(expert*12+feature)*64*64+threadIdx.x;
    F4 a={0,0,0,0},b={0,0,0,0};
    #pragma unroll UNROLL
    for(int i=0;i<64;++i) {
        uint4 g=weights[i*64], u=weights[(6*64+i)*64];
        uint4 v=me<pairs ? x[tx*256+i*4+kg] : uint4{};
        a=dot32(g,v,a); b=dot32(u,v,b);
    }
    #pragma unroll
    for(int t=0;t<4;t++){
        int p=ids[t*4+kg];
        if(p<pairs)act[p*96+feature*16+row]=BF(a[t]/(1.f+expf(-a[t]))*b[t]);
    }
}
template<int TILES>
__global__ __launch_bounds__(64) void down6(const uint4* __restrict__ x,const uint4* __restrict__ w,
                const int* __restrict__ sorted,const int* __restrict__ ex,const int* __restrict__ count,
                const float* __restrict__ s,int pairs,float* __restrict__ dest) {
    constexpr int F=128/TILES;
    int group=blockIdx.x/F,row=threadIdx.x%16,kg=threadIdx.x/16;
    if(group*16>=*count)return;
    int expert=ex[group],feature=blockIdx.x%F;
    const int* ids=sorted+group*16;
    int me=ids[row];
    int tx=me<pairs?me:0;
    // Reuse the same four pair IDs and probabilities across the output tiles.
    int route[4];
    float scale[4];
    #pragma unroll
    for (int r=0; r<4; ++r) {
        int p=ids[r*4+kg];
        route[r]=p;
        scale[r]=p<pairs ? s[p] : 0.f;
    }
    uint4 v[3];
    #pragma unroll
    for(int i=0;i<3;i++)v[i]=me<pairs ? x[tx*12+i*4+kg] : uint4{};
    #pragma unroll
    for(int t=0;t<TILES;t++){
        int f=feature*TILES+t;
        const uint4* weights=w+(expert*128+f)*3*64+threadIdx.x;
        F4 a={0,0,0,0};
        #pragma unroll
        for(int i=0;i<3;i++)a=dot32(weights[i*64],v[i],a);
        #pragma unroll
        for(int r=0;r<4;r++){
            int p=route[r];
            if(p<pairs)dest[p*2048+f*16+row]=a[r]*scale[r];
        }
    }
}
__global__ void mix(const float4* __restrict__ x,BF* __restrict__ y){
    int j=blockIdx.x*blockDim.x+threadIdx.x;
    int start=(j/512)*8*512+j%512;
    float4 a={};
    #pragma unroll
    for(int i=0;i<8;i++){
        float4 z=x[start+i*512];a.x+=z.x;a.y+=z.y;a.z+=z.z;a.w+=z.w;
    }
    y[j*4]=BF(a.x); y[j*4+1]=BF(a.y); y[j*4+2]=BF(a.z); y[j*4+3]=BF(a.w);
}
// Only used by the post-packed 128-expert BF16 path. Each row has eight
// distinct TopK experts, so each expert owns at most 16 token/route pairs.
__global__ void align4(const int* ids,int* sorted,int* experts,int* total,int pairs){
    int t=threadIdx.x;
    __shared__ int hist[128],group[128],active[2];
    hist[t]=0;
    for(int i=t;i<pairs*16;i+=128)sorted[i]=pairs;
    __syncthreads();
    int e=t<pairs?ids[t]:0;
    int pos=t<pairs?atomicAdd(hist+e,1):0;
    __syncthreads();
    unsigned long long bits=__ballot(hist[t]>0);
    int rank=__popcll(bits & ((1ull<<(t%64))-1ull));
    if(!(t%64))active[t/64]=__popcll(bits);
    __syncthreads();
    if(t>=64)rank+=active[0];
    if(hist[t]){experts[rank]=t;group[t]=rank;}
    if(!t)*total=(active[0]+active[1])*16;
    __syncthreads();
    if(t<pairs)sorted[group[e]*16+pos]=t;
    return;
}
// For 17..32 tokens a single expert may own two distinct tiles.
// No token route is copied to host. Keep the eight-way mix order fixed.
__global__ void align8(const int* ids,int* sorted,int* experts,int* total,int pairs){
    const int t=threadIdx.x;
    __shared__ int hist[128],base[128],tiles;
    if(t<128)hist[t]=0;
    if(t==0)tiles=0;
    for(int j=t;j<pairs*16;j+=256)sorted[j]=pairs;
    __syncthreads();
    int e=t<pairs?ids[t]:0;
    int pos=t<pairs?atomicAdd(hist+e,1):0;
    __syncthreads();
    if(t<128 && hist[t]){
        int n=(hist[t]+15)/16;
        int at=atomicAdd(&tiles,n);
        base[t]=at;
        experts[at]=t;
        if(n==2)experts[at+1]=t;
    }
    __syncthreads();
    if(t==0)*total=tiles*16;
    if(t<pairs)sorted[base[e]*16+pos]=t;
}
extern "C" void bw_align4(hipStream_t st,int device,int m,int *ids,int *sorted,int *ex,int *count){
    if(m>16)align8<<<1,256,0,st>>>(ids,sorted,ex,count,m*8);
    else align4<<<1,128,0,st>>>(ids,sorted,ex,count,m*8);
    static thread_local bool seen=false;
    if(!seen){fprintf(stderr,"BW_ALIGN4 dev=%d rows=%d\n",device,m);seen=true;}
}
// Load one contiguous projection tile per wave. FP32 partials alias the
// later down-projection scratch, retaining the original K order.
template<int U>
__global__ __launch_bounds__(64) void gate_part(const uint4* __restrict__ x,const uint4* __restrict__ w,
           const int* sorted,const int* ex,const int* count,int pairs,float* dst){
    int group=blockIdx.x/12,row=threadIdx.x%16,g=threadIdx.x/16;
    if(group*16>=*count)return;
    int feature=blockIdx.x%12;
    const int *ids=sorted+group*16;
    int me=ids[row],tx=me<pairs?me/8:0;
    const uint4* weights=w+(ex[group]*12+feature)*64*64+threadIdx.x;
    F4 a={0,0,0,0};
    #pragma unroll U
    for(int i=0;i<64;i++)a=dot32(weights[i*64],x[tx*256+i*4+g],a);
    #pragma unroll
    for(int t=0;t<4;t++){
        int p=ids[t*4+g];
        if(p<pairs)dst[p*192+feature*16+row]=a[t];
    }
    return;
}
__global__ void activated(const float* src,BF* dst){
    int j=blockIdx.x*96+threadIdx.x;
    int f=blockIdx.x*192+threadIdx.x;
    float a=src[f];dst[j]=BF(a/(1.f+expf(-a))*src[f+96]);
    return;
}

// Two waves cover one output tile. Route order and each K accumulation
// are identical to gate<>. Only the Up fragment crosses the LDS barrier.
template<int U>
__global__ __launch_bounds__(128) void paired_gate7(const uint4* __restrict__ x,const uint4* __restrict__ w,
                const int* __restrict__ sorted,const int* __restrict__ ex,const int* __restrict__ count,
                int pairs,BF* __restrict__ act) {
    int group=blockIdx.x/6, idx=threadIdx.x, lane=idx%64, row=lane%16, kg=lane/16;
    if(group*16>=*count)return;
    int expert=ex[group],feature=blockIdx.x%6;
    const int* ids=sorted+group*16;
    int me=ids[row],tx=me<pairs?me/8:0;
    const uint4* weights=w+(expert*12+feature+(idx/64)*6)*64*64+lane;
    F4 a={0,0,0,0};
    #pragma unroll U
    for(int i=0;i<64;++i) a=dot32(weights[i*64],x[tx*256+i*4+kg],a);
    __shared__ F4 up[64];
    if(idx>=64)up[lane]=a;
    __syncthreads();
    if(idx<64){
        F4 b=up[lane];
        #pragma unroll
        for(int t=0;t<4;t++){
            int p=ids[t*4+kg];
            if(p<pairs)act[p*96+feature*16+row]=BF(a[t]/(1.f+expf(-a[t]))*b[t]);
        }
    }
}
extern "C" int bw_pmoe(hipStream_t st,int t,int ua,int ub,const uint4*x,const uint4*w1,const uint4*w2,
    const float*s,const int*sorted,const int*exp,const int*total,BF*y,BF*scratch){
    const int n=t*8;
    if(t<1 || t>32)return -1;
    #define UP(K) gate<K><<<n*6,64,0,st>>>(x,w1,sorted,exp,total,n,scratch)
    float* tmp=reinterpret_cast<float*>(scratch+n*96);
    #define UP6(K) gate6<K><<<n*6,64,0,st>>>(x,w1,sorted,exp,total,n,scratch)
    #define U7(K) paired_gate7<K><<<n*6,128,0,st>>>(x,w1,sorted,exp,total,n,scratch)
    if(ua==21){U7(2);}else if(ua==22){U7(4);}else if(ua==23){U7(8);}else if(ua==24){U7(16);}
    else if(ua==2){UP(2);}else if(ua==12){UP6(2);}else if(ua==14){UP6(4);}else if(ua==18){UP6(8);}
    else if(ua==5 || ua==6){
        if(ua==5)gate_part<4><<<n*12,64,0,st>>>(x,w1,sorted,exp,total,n,tmp);
        else gate_part<8><<<n*12,64,0,st>>>(x,w1,sorted,exp,total,n,tmp);
        activated<<<n,96,0,st>>>(tmp,scratch);
    }else if(ua==4){UP(4);}else if(ua==8){UP(8);}else if(ua==16){UP(16);}else {UP(32);}
    #undef UP

    #define DN(K) down<K><<<n*(128/K),64,0,st>>>(reinterpret_cast<uint4*>(scratch),w2,sorted,exp,total,s,n,tmp)
    #define DN6(K) down6<K><<<n*(128/K),64,0,st>>>(reinterpret_cast<uint4*>(scratch),w2,sorted,exp,total,s,n,tmp)
    if(ub==12){DN6(2);}else if(ub==14){DN6(4);}else if(ub==18){DN6(8);}else if(ub==1){DN(1);}else if(ub==2){DN(2);}else if(ub==8){DN(8);}else{DN(4);}
    #undef DN
    mix<<<t*4,128,0,st>>>(reinterpret_cast<float4*>(tmp),y);
    return hipGetLastError();
}
