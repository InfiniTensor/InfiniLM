// Dense BF16 Mamba prefill with private state rows. Tiles >0 have all
// three history items in the input, so only tile zero ever touches state.
namespace mc11 {
using B=__hip_bfloat16;
constexpr int H=4096,T=32;
__global__ void prefill(B* __restrict__ y,const B* __restrict__ x,const B* __restrict__ w,
                        const B* __restrict__ bias,B* __restrict__ st,int n) {
    int ch=blockIdx.x*blockDim.x+threadIdx.x,row=blockIdx.y,begin=blockIdx.z*T;
    int base=row*H*n+ch;
    auto s=st+(row*H+ch)*3;
    float a=begin?float(x[base+(begin-3)*H]):float(s[0]);
    float b=begin?float(x[base+(begin-2)*H]):float(s[1]);
    float c=begin?float(x[base+(begin-1)*H]):float(s[2]);
    float w0=float(w[ch*4]),w1=float(w[ch*4+1]),w2=float(w[ch*4+2]),w3=float(w[ch*4+3]),z=float(bias[ch]);
    #pragma unroll 4
    for(int t=begin;t<begin+T&&t<n;++t){
        int i=base+t*H;
        float d=float(x[i]);
        float v=w0*a+w1*b+w2*c+w3*d;
        float r=float(B(v+z));
        y[i]=B(r/(1.0f+expf(-r)));
        a=b;b=c;c=d;
    }
    if(begin==0){
        s[0]=x[base+(n-3)*H];s[1]=x[base+(n-2)*H];s[2]=x[base+(n-1)*H];
    }
}
extern "C" int bw_conv11(hipStream_t stream,int batch,int n,void**args){
    if(batch<1 || batch>16 || n<3 || n>8448 || batch*n>65536)return 1;
    auto p=reinterpret_cast<B**>(args);
    prefill<<<dim3(H/128,batch,(n+T-1)/T),128,0,stream>>>(p[0],p[1],p[2],p[3],p[4],n);
    return hipGetLastError();
}
}
