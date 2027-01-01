#pragma once
#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
namespace infinilm::layers::bwq {
using namespace infinilm::runtime;
using namespace infinilm::execution::graph;
inline bool enabled(Runtime& rt,const Tensor& x){
    static const char *flag=std::getenv("BW_MOE");
    return flag && std::strcmp(flag,"1")==0 && rt.device().type()==Device::Type::kHygon
      && x && x->dtype()==DataType::kBFloat16 && x->is_contiguous()
      && (x->shape().back()==2048 || x->shape().back()==4096);
}
template<class F,class... T> void issue(Runtime& rt,F f,T... ts){
    if(rt.isGraphRecording()){
        auto captured=std::make_tuple(GraphTensor(rt,ts)...); auto fn=[f,captured]() mutable {std::apply(f,captured);};
        rt.addGraphOperator(std::make_shared<RecordedCall>(std::move(fn),true,false));
    }else f(ts...);
}
inline void topk(Runtime& rt,Tensor logits,Tensor scores,Tensor ids,Tensor scratch,bool norm){
    using Fn=void(*)(int,void*,long,long,long,void*,void*,void*,void*,int);
    static Fn op=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"bw_topk"));
    if(!op || logits->dtype()!=DataType::kBFloat16 || logits->size(1)!=128 || scores->size(1)!=8)
        throw std::runtime_error("BW_MOE requires bf16/128 experts/top8 and vLLM bridge");
    auto call=[&rt,norm](Tensor l,Tensor s,Tensor i,Tensor tmp){
        op(rt.device().index(),reinterpret_cast<void*>(rt.stream()),l->size(0),l->size(1),s->size(1),
            l->data(),s->data(),i->data(),tmp->data(),norm);
    };
    issue(rt,call,logits,scores,ids,scratch);
}
inline Tensor fused_decode(Runtime& rt,Tensor input,Tensor w13,Tensor w2,Tensor scores,Tensor ids){
    using Fn=int(*)(void*,int,int,void*,void*,void*,void*,void*,void*,void*);
    static Fn op=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"bw_experts"));
    const auto nt=input->size(0),h=input->size(1),mid=h*3/64;
    if(!op || w13->shape()!=Shape{128,2*mid,h} || w2->shape()!=Shape{128,h,mid}
      || !w13->is_contiguous() || !w2->is_contiguous() || w13->dtype()!=input->dtype() || w2->dtype()!=input->dtype()
      || ids->shape()!=Shape{nt,8} || ids->dtype()!=DataType::kInt32 || scores->dtype()!=DataType::kFloat32
      || scores->shape()!=ids->shape() || !ids->is_contiguous() || !scores->is_contiguous())
        throw std::runtime_error("BW_MOE unexpected TP8 decode tensors or missing HIP provider");
    const char *env=std::getenv("BW_GROUP");
    if(env && std::strcmp(env,"1")==0 && rt.isGraphRecording() && nt>=(h==2048?8u:4u)
        && (nt<=16 || (h==4096 && nt<=32 && std::getenv("BW_GROUP32")))
        && rt.graphSubmissionStream()==rt.stream() && !rt.recordingAuxiliaryBranch()){
        // Sorted routes, block metadata and native scratch share one stream-local lease.
        using Align=void(*)(void*,int,int,void*,void*,void*,void*);
        using Group=int(*)(void*,int,int,int,void*,void*,void*,void*,void*,void*,void*,void*,void*,void*);
        static Align align=reinterpret_cast<Align>(dlsym(RTLD_DEFAULT,"bw_align"));
        static Group group=reinterpret_cast<Group>(dlsym(RTLD_DEFAULT,"bw_group"));
        if(!align || !group)throw std::runtime_error("BW_GROUP missing grouped provider");
        auto out=Tensor::empty(rt,input->shape(),input->dtype());
        auto device=int(rt.device().index());
        void *st=reinterpret_cast<void*>(rt.stream());
        GraphTensor x(rt,input),up(rt,w13),down(rt,w2),s(rt,scores),i(rt,ids),y(rt,out);
        const size_t offset=(nt*8*17*sizeof(int)+sizeof(int)+255)&~size_t(255);
        const size_t bytes=offset+nt*8*(mid*2+h*4);
        auto run=[=](infini::ops::Handle &ws) mutable {
            auto sorted=static_cast<int*>(ws.workspace());
            auto ex=sorted+nt*8*16;
            auto total=ex+nt*8;
            auto scratch=static_cast<char*>(ws.workspace())+offset;
            align(st,device,nt,i->data(),sorted,ex,total);
            if(group(st,device,nt,h,x->data(),up->data(),down->data(),s->data(),i->data(),sorted,ex,total,y->data(),scratch))
                throw std::runtime_error("BW_GROUP launch failed");
            static thread_local bool by_size[33]={}; auto &logged=by_size[nt];
            if(!logged){fprintf(stderr,"BW_GROUP H=%zu B=%zu d=%d bytes=%zu\n",size_t(h),size_t(nt),device,bytes);logged=true;}
        };
        rt.addGraphOperator(std::make_shared<RecordedCall>(std::move(run),true,false,
           std::function<bool(const infini::ops::HostInputLookup &)>{},bytes));
        return out;
    }
    auto tmp=Tensor::empty(rt,{nt*8,mid},input->dtype());
    auto result=Tensor::empty(rt,input->shape(),input->dtype());
    auto call=[&rt,nt,h](Tensor x,Tensor up,Tensor down,Tensor s,Tensor i,Tensor a,Tensor out){
        if(op(reinterpret_cast<void*>(rt.stream()),nt,h,x->data(),up->data(),down->data(),s->data(),i->data(),a->data(),out->data()))
            throw std::runtime_error("BW_MOE HIP launch failed");
        static thread_local bool seen=false;
        if(!seen){fprintf(stderr,"BW_MOE fused decode H=%zu dev=%d\n",size_t(h),int(rt.device().index()));seen=true;}
    };
    issue(rt,call,input,w13,w2,scores,ids,tmp,result);
    return result;
}
}
