#pragma once
#include "../execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace infinilm::layers::bw {
using namespace infinilm::runtime;
using namespace infinilm::execution::graph;
using Fn=void(*)(int,int,void*,long,long,void*,void*,void*,double);
inline bool point(Runtime& rt,int op,const Tensor& a,const Tensor& b,const Tensor& w,double eps){
    static const char* flags=std::getenv("BW_POINT");
    static const bool video_prefill=std::getenv("BW_PREFILL_SILU")!=nullptr;
    if(!flags || rt.device().type()!=Device::Type::kHygon ||
       a->dtype()!=DataType::kBFloat16 || b->dtype()!=a->dtype() || !a->is_contiguous() || !b->is_contiguous() ||
       a->shape().empty() || !a->numel())return false;
    long n=a->shape().back(),m=a->numel()/n;
    const bool wide=video_prefill && op==2 && n==18944 && m>=512;
    if(!wide && (!std::strchr(flags,'0'+op) || n>8192))return false;
    if(n%8 || n<1024 || (op==2 ? (b->numel()!=a->numel()*2 || b->shape().back()!=2*n) :
       (b->shape()!=a->shape() || !w || w->dtype()!=a->dtype() || !w->is_contiguous() || w->numel()!=n)))return false;
    static Fn fn=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"bw_point"));
    if(!fn)throw std::runtime_error("Requested BW_POINT but bw_point not loaded");
    auto run=[&rt,op,m,n,eps](Tensor x,Tensor y,Tensor z){
        fn(op,rt.device().index(),reinterpret_cast<void*>(rt.stream()),m,n,x->data(),y->data(),z?z->data():nullptr,eps);
    };
    if(rt.isGraphRecording()){
        GraphTensor x(rt,a),y(rt,b),z(rt,w?w:a);
        rt.addGraphOperator(std::make_shared<RecordedCall>([=](){run(x,y,z);},true,false));
    }else run(a,b,w);
    return true;
}
}
