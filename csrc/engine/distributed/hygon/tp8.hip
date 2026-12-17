// Single engine, TP8 on one fully connected gfx936 node.
// Each block owns one scratch stripe across launches, even as M changes.
// A BF16 scatter and an FP32 sum followed by a BF16 multicast. Reusing
// either buffer requires receiving every peer's intervening barrier.
#include <hip/hip_runtime.h>
#include <cstdint>
#include <cstdio>
namespace {
constexpr int P=8, T=128, maxRows=64;
constexpr int stripes=maxRows*4096/(8*P*T);
struct alignas(16) Pack { uint32_t v[4]; };
struct alignas(256) Stripe {
    uint32_t tick, fault;
    alignas(128) uint32_t ready[2][P];
    alignas(256) Pack data[2][P][T];
};
struct PeerTable { Stripe* p[P]; };
PeerTable peers{};
bool active=false;
template<int phase>
__device__ __forceinline__ void exchange(PeerTable tab,Stripe& mine,unsigned me,uint32_t ticket){
    const int lane=threadIdx.x;
    __threadfence_system();
    __syncthreads();
    if(lane<P){
        __atomic_store_n(&tab.p[lane][blockIdx.x].ready[phase][me],ticket,__ATOMIC_RELEASE);
        auto t=wall_clock64();
        while(__atomic_load_n(&mine.ready[phase][lane],__ATOMIC_ACQUIRE)!=ticket){
            if(wall_clock64()-t>75000000ull) {mine.fault=phase+1;break;}
        }
    }
    __syncthreads();
}
__device__ __forceinline__ Pack sum8(Stripe& local,int lane){
    float a[8]={};
    #pragma unroll
    for(int s=0;s<P;s++){
        auto x=local.data[0][s][lane];
        #pragma unroll
        for(int k=0;k<4;k++){
            a[2*k]+=__uint_as_float(x.v[k]<<16);
            a[2*k+1]+=__uint_as_float(x.v[k]&0xffff0000u);
        }
    }
    Pack ans;
    #pragma unroll
    for(int k=0;k<4;k++)
        ans.v[k]=(__float_as_uint(a[2*k])>>16)|(__float_as_uint(a[2*k+1])&0xffff0000u);
    return ans;
}
__global__ void combine(PeerTable tab, unsigned me,
                        const Pack* __restrict__ x,Pack* __restrict__ y,int shard){
    const int lane=threadIdx.x,b=blockIdx.x,index=b*T+lane;
    auto& local=tab.p[me][b];
    const uint32_t ticket=local.tick+1;
    if(index<shard){
        #pragma unroll
        for(int j=0;j<P;j++){
            int dst=(me+j)&7;
            tab.p[dst][b].data[0][me][lane]=x[dst*shard+index];
        }
    }
    exchange<0>(tab,local,me,ticket);
    if(index<shard){
        const Pack s=sum8(local,lane);
        #pragma unroll
        for(int j=0;j<P;j++) tab.p[(me+j)&7][b].data[1][me][lane]=s;
    }
    exchange<1>(tab,local,me,ticket);
    if(index<shard){
        #pragma unroll
        for(int j=0;j<P;j++) y[j*shard+index]=local.data[1][j][lane];
    }
    if(lane==0)local.tick=ticket;
    return;
}
}
#define TRY(expr) do {hipError_t e=(expr);if(e!=hipSuccess){fprintf(stderr,"TP8 %d %s\n",__LINE__,hipGetErrorString(e));return -__LINE__;}}while(0)
extern "C" int ind03_init(){
    if(active)return 0;
    int count,prev;
    TRY(hipGetDeviceCount(&count));if(count!=P)return -1;
    TRY(hipGetDevice(&prev));
    for(int r=0;r<P;r++){
        TRY(hipSetDevice(r));
        for(int j=0;j<P;j++) if(j!=r){
            int yes=0;TRY(hipDeviceCanAccessPeer(&yes,r,j));if(!yes)return -2;
            auto e=hipDeviceEnablePeerAccess(j,0);
            if(e==hipErrorPeerAccessAlreadyEnabled){(void)hipGetLastError();}
            else if(e!=hipSuccess)return -3;
        }
        TRY(hipExtMallocWithFlags((void**)&peers.p[r],stripes*sizeof(Stripe),hipDeviceMallocUncached));
        TRY(hipMemset(peers.p[r],0,stripes*sizeof(Stripe)));
        TRY(hipDeviceSynchronize());
    }
    TRY(hipSetDevice(prev));
    active=true;
    return 0;
}
extern "C" int ind03_ar(int rank,const void* input,void* output,int rows,void* stream){
    if(!active||unsigned(rank)>=P||rows<1||rows>maxRows||!input||!output||
       ((uintptr_t(input)|uintptr_t(output))&15u))return -1;
    int n=rows*64;
    combine<<<(n+T-1)/T,T,0,(hipStream_t)stream>>>(peers,rank,(const Pack*)input,(Pack*)output,n);
    return int(hipGetLastError());
}
extern "C" int ind03_check(){
    int prev;TRY(hipGetDevice(&prev));
    for(int r=0;r<8;r++){
        TRY(hipSetDevice(r));
        for(int b=0;b<stripes;b++){
            uint32_t code=0;
            TRY(hipMemcpy(&code,&peers.p[r][b].fault,sizeof(code),hipMemcpyDeviceToHost));
            if(code){
                fprintf(stderr,"incomplete exchange rank=%d stripe=%d phase=%u\n",r,b,code);
                return -1;
            }
        }
    }
    TRY(hipSetDevice(prev));
    return 0;
}
