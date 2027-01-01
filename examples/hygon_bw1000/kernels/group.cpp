#include <infini/ops.h>
#include "base/moe_fused_dense.h"
#include <cstdio>
using namespace infini::ops;
extern "C" int bw_group(void *st,int d,int t,int h,void*x,void*w1,void*w2,void*s,void*ids,void*sorted,void*exp,void*total,void*out,void*workspace){
 try{
  using S=Tensor::Size;
  const S m=t,n=h,i=h*3/64;
  auto dtype=DataType::kBFloat16,ii=DataType::kInt32;
  Device d0(Device::Type::kHygon,d);
  Handle handle;handle.set_stream(st);handle.set_workspace(workspace);
  handle.set_workspace_size_in_bytes(m*8*(2*i+4*n));
  Tensor a(x,{m,n},dtype,d0),up(w1,{128,2*i,n},dtype,d0),down(w2,{128,n,i},dtype,d0),
     scores(s,{m,8},DataType::kFloat32,d0),ind(ids,{m,8},ii,d0),permuted(sorted,{m*8*16},ii,d0),
     experts(exp,{m*8},ii,d0),count(total,{1},ii,d0),y(out,{m,n},dtype,d0);
  const std::optional<Tensor> none{};
  MoeFusedDense::Call(handle,MoeFusedDense::DefaultConfig(d0.type()),y,a,up,down,scores,ind,permuted,experts,count,size_t(16),none,none);
  return 0;
 }catch(const std::exception &e){fprintf(stderr,"group failed: %s\n",e.what());return 1;}
}
