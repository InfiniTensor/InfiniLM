namespace fast_decode {
using B = __hip_bfloat16;
struct alignas(8) B4 { B v[4]; };
struct alignas(16) F4 { float v[4]; };
__global__ void scan4(B *__restrict__ out, const B *__restrict__ x, const B *__restrict__ dt,
                      const B *__restrict__ b, const B *__restrict__ c, const B4 *__restrict__ alog,
                      const B *__restrict__ d, const B *__restrict__ gate, const B *__restrict__ bias,
                      F4 *state, const Direct *route, int layer) {
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int lane = tid % 4, ch = tid / 4, row = blockIdx.y;
    const int idx = row * H + ch;
    const int slot = route->rows[row];
    F4 *pool = static_cast<F4 *>(route->pools[2*layer + 1]);
    const B4 a = alog[tid], u = reinterpret_cast<const B4 *>(b)[row*40+lane];
    const B4 v = reinterpret_cast<const B4 *>(c)[row*40+lane];
    float z = float(dt[idx]) + float(bias[ch]);
    float xt = float(x[idx]), g = float(gate[row*2*H+ch]), skip = float(d[ch]);
    F4 *p = (route->live ? pool + slot*H*4 : state + row*H*4) + tid;
    F4 s = *p;
    float step = z > 20.f ? z : log1pf(expf(z));
    float y = 0;
    #pragma unroll
    for (int j=0; j<4; ++j) {
        float scale = -expf(float(a.v[j]));
        float val = expf(scale*step)*s.v[j] + step*float(u.v[j])*xt;
        s.v[j] = val;
        y += val*float(v.v[j]);
    }
    *p = s;
    y += __shfl_down(y,2,4);
    y += __shfl_down(y,1,4);
    if (!lane) out[idx] = B((y+skip*xt)*(g/(1.f+expf(-g))));
    return;
}
}
