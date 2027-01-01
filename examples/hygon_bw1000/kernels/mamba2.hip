#include <type_traits>
#include <cstdlib>
// Each recurrent graph owns the device descriptor. Refresh on the replay
// stream only after warmup/capture. Non-identity and forked routes use scratch.
namespace {
struct Direct {
    void *pools[96];
    int rows[16];
    int live;
};
__global__ void update_route(Direct *dst,Direct d){
 int tid=threadIdx.x;
 if(tid<96)dst->pools[tid]=d.pools[tid];
 if(tid<16)dst->rows[tid]=d.rows[tid];
 if(tid==0)dst->live=d.live;
}
template<class T>
__global__ void conv_packed(T*out,const T*x,const T*w,const T*bias,T*state,Direct*route,int layer){
 int ch=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y;
 T *st=route && route->live ? static_cast<T*>(route->pools[2*layer])+route->rows[row]*H*3 : state+row*H*3;
 st+=3*ch;
 T u=x[row*2*H+ch];
 float a=float(st[0])*float(w[4*ch])+float(st[1])*float(w[4*ch+1])
            +float(st[2])*float(w[4*ch+2])+float(u)*float(w[4*ch+3]);
 float r=float(T(a+float(bias[ch])));
 st[0]=st[1];st[1]=st[2];st[2]=u;
 out[row*H+ch]=T(r/(1.f+expf(-r)));
}
template<class T>
__global__ void scan_packed(T*out,const T*x,const T*dt,const T*b,const T*c,const T*alog,const T*d,
                           const T*gate,const T*bias,float*state,Direct*route,int layer){
 // Channel-major SSM state. Four lanes per channel, four contiguous states per lane.
 int lane=threadIdx.x%4,ch=(blockIdx.x*blockDim.x+threadIdx.x)/4,row=blockIdx.y;
 int idx=row*H+ch;
 float *st=route && route->live ? static_cast<float*>(route->pools[2*layer+1])+route->rows[row]*H*N : state+row*H*N;
 st+=ch*N+lane*4;
 float4 s=*reinterpret_cast<float4*>(st);
 float xt=float(x[idx]),z=float(dt[idx])+float(bias[ch]);
 float step=z>20.f ? z : log1pf(expf(z)), y=0.f;
 #pragma unroll
 for(int j=0;j<4;j++){
   int v=lane*4+j;
   float a=-expf(float(alog[ch*N+v]));
   float val=expf(a*step)*reinterpret_cast<float*>(&s)[j]+step*float(b[row*160+v])*xt;
   reinterpret_cast<float*>(&s)[j]=val;
   y+=val*float(c[row*160+v]);
 }
 *reinterpret_cast<float4*>(st)=s;
 y+=__shfl_down(y,2,4);y+=__shfl_down(y,1,4);
 if(!lane){y+=float(d[ch])*xt;float g=float(gate[row*2*H+ch]);out[idx]=T(y*(g/(1.f+expf(-g))));}
}
#include "quick.hip"
template<class T> void exec_pack(hipStream_t stream,int op,int batch,int layer,void**args,Direct*r){
 auto p=reinterpret_cast<T**>(args);
 if(!op)conv_packed<T><<<dim3(H/128,batch),128,0,stream>>>(p[0],p[1],p[2],p[3],p[4],r,layer);
 else if (std::is_same_v<T, __hip_bfloat16> && batch == 4 && r && std::getenv("BW_SCAN4")) {
     using namespace fast_decode;
     auto q = reinterpret_cast<B **>(args);
     scan4<<<dim3(H*4/256,batch),256,0,stream>>>(q[0],q[1],q[2],q[3],q[4],
              static_cast<B4*>(args[5]),q[6],q[7],q[8],static_cast<F4*>(args[9]),r,layer);
 }
 else scan_packed<T><<<dim3(H*4/128,batch),128,0,stream>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],static_cast<float*>(args[9]),r,layer);
}
}
extern "C" int bw_bind_state(hipStream_t st,Direct*dst,void**live,int*rows,int b,int direct){
 if(b<1||b>16 ||sizeof(Direct)>1024)return 1;
 Direct d{}; d.live=direct;
 for(int j=0;j<96;++j)d.pools[j]=live[j];
 for(int i=0;i<b;++i)d.rows[i]=rows[i];
 update_route<<<1,128,0,st>>>(dst,d);
 return hipGetLastError();
}
extern "C" int bw_packed(hipStream_t st,int op,int type,int batch,int layer,void**a,Direct*d){
 if(layer<0||layer>=48||batch<1||batch>16)return 1;
 if(type==0)exec_pack<float>(st,op,batch,layer,a,d);
 else if(type==1)exec_pack<__hip_bfloat16>(st,op,batch,layer,a,d);
 else return 2;
 return hipGetLastError();
}
