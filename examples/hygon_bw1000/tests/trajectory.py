from pathlib import Path
import ctypes as c,torch as t
P,I=c.c_void_p,c.c_int
ss=c.CDLL(str(Path('bw_scan.so').resolve()))
ss.bw_recurrent.argtypes=[P,I,I,I,I,P]
ss.bw_packed.argtypes=[P,I,I,I,I,P,P]
ss.bw_bind_state.argtypes=[P,P,P,P,I,I]
def addr(*a):return (P*len(a))(*(x.data_ptr() for x in a))
t.manual_seed(552)
stream=t.cuda.Stream()
with t.cuda.stream(stream),t.inference_mode():
 st=stream.cuda_stream;h=4096;n=16
 for b in (1,4,16):
  for dtype in (t.bfloat16,t.float32):
   def r(*s,dt=dtype):return t.randn(*s,device='cuda',dtype=dt)*.3
   bf=int(dtype==t.bfloat16)
   c0=r(b,h,3);s0=r(b,h,n,dt=t.float32)
   c1=c0.flip(0).contiguous().clone();s1=s0.flip(0).contiguous().clone()
   route=t.zeros(256,device='cuda',dtype=t.int32)
   slots=addr(*([c1,s1]*48))
   rows=(I*b)(*range(b-1,-1,-1))
   assert not ss.bw_bind_state(st,route.data_ptr(),slots,rows,b,1)
   x=r(b,h*2);bc=r(b,160);dt=r(b,h);a=r(h,n);d=r(h);z=r(h);w=r(h,4);bias=r(h)
   v0=r(b,h);v1=r(b,h);out0=r(b,h);out1=r(b,h)
   sm=r(b,h,3);sn=r(b,h,n,dt=t.float32)
   def both():
    vals=[x[:,:h].contiguous(),x[:,h:].contiguous(),bc[:,128:144].contiguous(),bc[:,144:].contiguous()]
    assert not ss.bw_recurrent(st,0,bf,b,1,addr(v0,vals[0],w,bias,c0))
    assert not ss.bw_recurrent(st,1,bf,b,1,addr(out0,v0,dt,vals[2],vals[3],a,d,vals[1],z,s0))
    assert not ss.bw_packed(st,0,bf,b,19,addr(v1,x,w,bias,sm),route.data_ptr())
    assert not ss.bw_packed(st,1,bf,b,19,addr(out1,v1,dt,bc[:,128:],bc[:,144:],a,d,x[:,h:],z,sn),route.data_ptr())
   both()
   g=t.cuda.CUDAGraph()
   with t.cuda.graph(g,stream=stream):both()
   total=0;maxerr=0;state_err=0
   for step in range(128):
    x.normal_(0,.3);bc.normal_(0,.3);dt.normal_(0,.3)
    g.replay()
    assert t.equal(c0,c1.flip(0)) and t.equal(v0,v1)
    state_err=max(state_err,(s0-s1.flip(0)).abs().max().item())
    assert t.allclose(s0,s1.flip(0),rtol=1e-5,atol=1e-6)
    assert t.allclose(out0,out1,rtol=.01,atol=1e-5)
    total+=(out0!=out1).sum().item()
    maxerr=max(maxerr,(out0.float()-out1.float()).abs().max().item())
   print(b,str(dtype),'steps=128','state_max',state_err,'out_max',maxerr,'unequal',total,'of',128*h*b,flush=True)
print('TRAJECTORY_OK')
