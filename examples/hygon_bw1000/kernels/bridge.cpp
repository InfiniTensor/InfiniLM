#include <ATen/ATen.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/hip/HIPGuard.h>
#include <c10/hip/HIPStream.h>
#include <cstdio>
using namespace at;
using namespace c10;
static at::Tensor view(void *p,at::IntArrayRef shape,int d, at::ScalarType dtype=at::kBFloat16) {
  return at::from_blob(p,shape,at::TensorOptions().dtype(dtype).device(at::kCUDA,d));
}
extern "C" void bw_point(int key, int d, void *stream, long m, long n, void *a, void *b, void *w, double epsilon){
  c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal((hipStream_t)stream,d));
  c10::InferenceMode guard;
  static const auto add=c10::Dispatcher::singleton().findSchemaOrThrow("_C::fused_add_rms_norm","");
  static const auto rms=c10::Dispatcher::singleton().findSchemaOrThrow("_C::rms_norm","");
  static const auto mul=c10::Dispatcher::singleton().findSchemaOrThrow("_C::silu_and_mul","");
  static thread_local bool seen[3]={};
  if(!seen[key]){fprintf(stderr,"BW_OP key=%d device=%d rows=%ld n=%ld\n",key,d,m,n);seen[key]=true;}
  std::vector<c10::IValue> st{view(a,{m,n},d),view(b,{m,key==2 ? 2*n : n},d)};
  if(key!=2){st.emplace_back(view(w,{n},d));st.emplace_back(epsilon);}
  (key==2?mul:(key==1?add:rms)).callBoxed(&st);
}
#include "route.inc"
#include "align.inc"
