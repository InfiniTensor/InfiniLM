// Prefetch a small tile of token data, then consume in temporal order.
// Keep each state update and each dot product in the original order.
#include <hip/hip_runtime.h>
#include <hip/hip_bf16.h>
namespace s9 {
using T=__hip_bfloat16;
constexpr int N=16,H=4096;
template<int W>
__global__ void ahead(T* __restrict__ out, const T* __restrict__ x,const T* __restrict__ dt,
 const T* __restrict__ b,const T* __restrict__ c,const T* __restrict__ alog,const T* __restrict__ d,
 const T* __restrict__ gate,const T* __restrict__ bias,float* __restrict__ st,int len){
 int ch=blockIdx.x*blockDim.x+threadIdx.x, row=blockIdx.y;
 float a[N],s[N];
 #pragma unroll
 for(int j=0;j<N;j++){
    a[j]=-expf(float(alog[ch*N+j]));
    s[j]=st[(row*H+ch)*N+j];
 }
 float shift=float(bias[ch]),skip=float(d[ch]);
 for(int t=0;t<len;t+=W){
    T xv[W],dv[W],gv[W];
    #pragma unroll
    for(int q=0;q<W;q++){
       int i=(row*len+t+q)*H+ch;
       xv[q]=x[i];dv[q]=dt[i];gv[q]=gate[i];
    }
    #pragma unroll
    for(int q=0;q<W;q++){
       int pos=row*len+t+q;
       float xt=float(xv[q]),z=float(dv[q])+shift;
       float step=z>20.f?z:log1pf(expf(z)),y=0;
       #pragma unroll
       for(int j=0;j<N;j++){
          s[j]=expf(a[j]*step)*s[j]+step*float(b[pos*N+j])*xt;
          y+=s[j]*float(c[pos*N+j]);
       }
       y+=skip*xt;
       float g=float(gv[q]);
       out[pos*H+ch]=T(y*(g/(1.f+expf(-g))));
    }
 }
 #pragma unroll
 for(int j=0;j<N;j++)st[(row*H+ch)*N+j]=s[j];
}
extern "C" int sample9(hipStream_t st,int w,int batch,int len,void**args) {
 auto p=reinterpret_cast<T**>(args);
 if(batch<1 || batch>16 || len<1 || len%8 || batch*long(len)>65536)return 1;
 #define LAUNCH(W) ahead<W><<<dim3(H/64,batch),64,0,st>>>(p[0],p[1],p[2],p[3],p[4],p[5],p[6],p[7],p[8],static_cast<float*>(args[9]),len)
 switch(w){case 2:LAUNCH(2);break;case 4:LAUNCH(4);break;case 8:LAUNCH(8);break;default:return 1;}
 #undef LAUNCH
 return hipGetLastError();
}
}
