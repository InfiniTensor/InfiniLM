#pragma once
#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>

namespace infinilm::layers::bwr {
using namespace infinilm::runtime;
using namespace infinilm::execution::graph;
inline bool enabled(Runtime& rt) {
    static const char* mode=std::getenv("BW_SCAN");
    return mode && std::strcmp(mode,"1")==0 && rt.device().type()==Device::Type::kHygon;
}
inline thread_local Tensor packed_table;
inline bool kernel(Runtime& rt,int key, std::initializer_list<Tensor> args, int layer=-1) {
    if (!enabled(rt))return false;
    const auto &out=*args.begin();
    if(!out || out->ndim()!=3 || out->size(2)!=4096 || !out->numel())return false;
    const auto b=out->size(0),len=out->size(1);
    const bool fast_prefill = !key && len>=3 && len<=8448 && b<=16 && b*len<=65536 &&
        std::getenv("BW_CONV11") && layer<0 && !rt.isGraphRecording() && out->dtype()==DataType::kBFloat16;
    if((!key && len!=1 && !fast_prefill) || (key && args.size()!=10) || (!key && args.size()!=5))return false;
    const int kind=out->dtype()==DataType::kFloat32?0:out->dtype()==DataType::kBFloat16?1:
                   out->dtype()==DataType::kFloat16?2:-1;
    if(kind<0)return false;
    const auto h=out->size(2),tokens=b*len;
    const std::vector<size_t> sizes=key?
      std::vector<size_t>{tokens*h,tokens*h,tokens*h,tokens*16,tokens*16,h*16,h,tokens*h,h,b*h*16}:
      std::vector<size_t>{tokens*h,tokens*h,h*4,h,b*h*3};
    size_t i=0;
    for(auto& a:args){
        const bool sliced=layer>=0 && ((!key && i==1) || (key && (i==3 || i==4 || i==7)));
        if(!a || (sliced ? (a->stride(2)!=1 || (b>1 && a->stride(0)!=((!key || i==7)?8192:160))) : !a->is_contiguous()) || a->device()!=rt.device() || a->numel()!=sizes[i] ||
           a->dtype()!=(i==9?DataType::kFloat32:out->dtype()))return false;
        ++i;
    }
    if(fast_prefill){
        using Conv=int(*)(void*,int,int,void**);
        static auto call=reinterpret_cast<Conv>(dlsym(RTLD_DEFAULT,"bw_conv11"));
        if(!call)return false;
        void* p[5];int j=0;
        for(auto v:args)p[j++]=v->data();
        if(call(reinterpret_cast<void*>(rt.stream()),int(b),int(len),p))
            throw std::runtime_error("BW_CONV11 prefill failed");
        static thread_local bool seen=false;
        if(!seen){fprintf(stderr,"BW_CONV11 tile=32 threads=128\n");seen=true;}
        return true;
    }
    using Fn=int(*)(void*,int,int,int,int,void**);
    static Fn fn=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"bw_recurrent"));
    if(!fn)throw std::runtime_error("BW_SCAN not loaded");
    std::vector<GraphTensor> views;
    for(auto& a:args)views.emplace_back(rt,a);
    if (layer>=0) {
        using Packed=int(*)(void*,int,int,int,int,void**,void*);
        static Packed pack=reinterpret_cast<Packed>(dlsym(RTLD_DEFAULT,"bw_packed"));
        if(!pack || !packed_table || len!=1)throw std::runtime_error("Missing packed Mamba provider");
        GraphTensor table(rt,packed_table);
        auto invoke=[&rt,views,table,key,kind,b,layer]() mutable {
            void *v[10];size_t n=0;for (auto& x:views)v[n++]=x->data();
            if(pack(reinterpret_cast<void*>(rt.stream()),key,kind,b,layer,v,table->data()))
               throw std::runtime_error("BW_PACKED launch failed");
        };
        if(rt.isGraphRecording())rt.addGraphOperator(std::make_shared<RecordedCall>(std::move(invoke),true,false));
        else invoke();
        return true;
    }
    auto run=[&rt,key,b,len,kind,views]() mutable {
        void *v[10];size_t n=0;
        for(auto& x:views)v[n++]=x->data();
        if(fn(reinterpret_cast<void*>(rt.stream()),key,kind,b,len,v))
            throw std::runtime_error("BW_SCAN launch failed");
        static thread_local bool seen[2][2]={};
        if(!seen[key][len==1]){
            fprintf(stderr,"BW_SCAN op=%d dtype=%d b=%zu len=%zu\n",key,kind,size_t(b),size_t(len));
            seen[key][len==1]=true;
        }
    };
    if(rt.isGraphRecording())rt.addGraphOperator(std::make_shared<RecordedCall>(std::move(run),true,false));
    else run();
    return true;
}
template<class Pools,class Route>
bool transfer(Runtime& rt,bool store,size_t b,Pools &live,Pools &scratch,const Route& route){
    if(!enabled(rt) || b>16 || !b || live.size()!=96 || scratch.size()!=96)return false;
    using Fn=int(*)(void*,int,int,int,void**,void**,int*);
    static Fn fn=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"bw_rows"));
    if(!fn)throw std::runtime_error("BW_SCAN transfer unavailable");
    int slots[16];
    size_t stride=scratch.at(0)->nbytes()/b;
    if(stride!=4096*3*2 && stride!=4096*3*4)return false;
    void* a[96];void* d[96];
    for(size_t i=0;i<b;i++){
        auto slot=store?route.final.at(i):route.initial.at(i);
        if(slot>=live.front()->size(0) || (store && !slot))throw std::runtime_error("invalid recurrent index");
        slots[i]=int(slot);
    }
    for(size_t j=0;j<96;j++){
        size_t bytes=j%2?4096*16*4:stride;
        if(live[j]->nbytes()!=live.front()->size(0)*bytes || scratch[j]->nbytes()!=b*bytes ||
           !live[j]->is_contiguous() || !scratch[j]->is_contiguous())return false;
        a[j]=live[j]->data();d[j]=scratch[j]->data();
    }
    if(fn(reinterpret_cast<void*>(rt.stream()),int(store),int(b),int(stride),a,d,slots))
        throw std::runtime_error("BW_SCAN transfer failed");
    static thread_local bool seen=false;
    if(!seen){fprintf(stderr,"BW_ROWS bulk=96\n");seen=true;}
    return true;
}
}
