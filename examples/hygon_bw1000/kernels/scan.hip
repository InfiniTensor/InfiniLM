#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
#include <hip/hip_fp16.h>
#include <cstdint>
#include "fast.hip"
namespace {
constexpr int H=4096,N=16,Slots=96;
template<typename T>
__global__ void conv_next(T* out,const T* x,const T* w,const T* bias,T* st){
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const int j=k%H;
    const float u=float(st[k*3])*float(w[j*4])+float(st[k*3+1])*float(w[j*4+1])
                 +float(st[k*3+2])*float(w[j*4+2])+float(x[k])*float(w[j*4+3]);
    const float r=float(T(u+float(bias[j])));
    st[3*k]=st[3*k+1]; st[3*k+1]=st[3*k+2]; st[3*k+2]=x[k];
    out[k]=T(r/(1.f+expf(-r)));
}
template<typename T>
__global__ void scan(T* out,const T* x,const T* dt,const T* b,const T* c,const T* alog,const T* d,
                     const T* gate,const T* bias,float* st,int len){
    const int k=blockIdx.x*blockDim.x+threadIdx.x;
    const int ch=k%H, row=k/H;
    float a[N],s[N];
    #pragma unroll
    for(int j=0;j<N;j++){
        a[j]=-expf(float(alog[ch*N+j]));
        s[j]=st[k*N+j];
    }
    for(int t=0;t<len;t++){
        const int pos=row*len+t,idx=pos*H+ch;
        const float xt=float(x[idx]),z=float(dt[idx])+float(bias[ch]);
        const float step=z>20.f ? z : log1pf(expf(z));
        float y=0;
        #pragma unroll
        for(int j=0;j<N;j++){
            s[j]=expf(a[j]*step)*s[j]+step*float(b[pos*N+j])*xt;
            y+=s[j]*float(c[pos*N+j]);
        }
        y+=float(d[ch])*xt;
        const float g=float(gate[idx]);
        out[idx]=T(y*(g/(1.f+expf(-g))));
    }
    #pragma unroll
    for(int j=0;j<N;j++)st[k*N+j]=s[j];
}
struct Rows {
    uint4* live[Slots];
    uint4* scratch[Slots];
    int route[16];
    int conv;
};
template<bool Store>__global__ void move_rows(Rows p){
    int slot=blockIdx.z*2, r=blockIdx.y;
    int u=blockIdx.x*blockDim.x+threadIdx.x;
    int elements=p.conv;
    if(u>=p.conv){u-=p.conv;slot++;elements=H*N/4;}
    if(u>=elements)return;
    auto* a=p.live[slot]+p.route[r]*elements;
    auto* b=p.scratch[slot]+r*elements;
    if(Store)a[u]=b[u];else b[u]=a[u];
}
template<typename T>void launch(hipStream_t stream,int op,int batch,int len,void** args){
    auto p=reinterpret_cast<T**>(args);
    if(op==0)conv_next<T><<<batch*H/128,128,0,stream>>>(p[0],p[1],p[2],p[3],p[4]);
    else scan<T><<<batch*H/128,128,0,stream>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],static_cast<float*>(args[9]),len);
}
}
extern "C" int bw_recurrent(hipStream_t stream,int op,int dtype,int batch,int len,void**args){
    if(batch<1 || len<1 || (op==0 && len!=1))return -1;
    // Exact math, longer register staging only for small uniform prefill.
    if(op==1 && dtype==1 && batch>=1 && batch<=4 && len>=1024 && len<=8192 && len%8==0){
        return s9::sample9(stream,8,batch,len,args);
    }
    if(dtype==0)launch<float>(stream,op,batch,len,args);
    else if(dtype==1)launch<__hip_bfloat16>(stream,op,batch,len,args);
    else if(dtype==2)launch<__half>(stream,op,batch,len,args);
    else return -2;
    return int(hipGetLastError());
}
extern "C" int bw_rows(hipStream_t st,int store,int batch,int convbytes,void** live,void** scratch,int* route){
    if(batch<1 || batch>16 || (convbytes!=H*3*4 && convbytes!=H*3*2))return -1;
    Rows args{};args.conv=convbytes/16;
    for(int j=0;j<Slots;j++){args.live[j]=(uint4*)live[j];args.scratch[j]=(uint4*)scratch[j];}
    for(int j=0;j<batch;j++)args.route[j]=route[j];
    dim3 grid((args.conv+H*N/4+255)/256,batch,Slots/2);
    if(store)move_rows<true><<<grid,256,0,st>>>(args);
    else move_rows<false><<<grid,256,0,st>>>(args);
    return int(hipGetLastError());
}
#include "mamba2.hip"
#include "res9.hip"
#include "conv11.hip"

#include "norm.hip"
#include "gemv.hip"
