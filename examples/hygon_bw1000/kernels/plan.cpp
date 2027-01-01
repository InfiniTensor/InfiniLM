#define ROCBLAS_BETA_FEATURES_API
#include <rocblas/rocblas.h>
#include <hip/hip_runtime_api.h>
#include <fstream>
#include <map>
#include <tuple>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>
#include <cstdlib>
namespace {
using Key=std::tuple<int,int,int>;
struct DB{
 std::map<Key,int> opt;
 std::string version;
 DB(){
  char ver[128]={};
  if(rocblas_get_version_string(ver,sizeof(ver))!=rocblas_status_success)return;
  version=ver;
  if(const char* path=getenv("BW_PLAN")){
   std::ifstream f(path);
   std::string want;int m,n,k,s;
   if((f>>want) && want==version)while(f>>m>>n>>k>>s)if(s>0)opt[{m,n,k}]=s;
  }
 }
};
DB& db(){static DB d;return d;}
struct Rank{
 rocblas_handle h=nullptr;
 hipStream_t st=nullptr;
 std::map<Key,int> verified;
 bool open(hipStream_t stream){
  if(!h){
   if(rocblas_create_handle(&h)!=rocblas_status_success)return false;
   if(rocblas_set_device_memory_size(h,64ULL<<20)!=rocblas_status_success){rocblas_destroy_handle(h);h=nullptr;return false;}
  }
  if(st!=stream){
   if(rocblas_set_stream(h,stream)!=rocblas_status_success)return false;
   st=stream;
  }
  return true;
 }
 ~Rank(){if(h)rocblas_destroy_handle(h);}
};
thread_local Rank ctx;
constexpr auto bf=rocblas_datatype_bf16_r,fp=rocblas_datatype_f32_r;
constexpr auto tr=rocblas_operation_transpose,nt=rocblas_operation_none;
constexpr auto ind=rocblas_gemm_algo_solution_index;
}
extern "C" const char* bw_version(){return db().version.c_str();}
extern "C" int bw_list(hipStream_t stream,int m,int n,int k,void*x,void*w,void*y,int*ids,int size){
 if(!ctx.open(stream))return -1;
 float a=1,b=0;
 rocblas_int l=size;
 auto status=rocblas_gemm_ex_get_solutions(ctx.h,tr,nt,n,m,k,&a,w,bf,k,x,bf,k,&b,y,bf,n,y,bf,n,fp,ind,0,ids,&l);
 return status==rocblas_status_success?l:-2;
}
extern "C" int bw_choose(int m,int n,int k){
 auto it=db().opt.find({m,n,k});
 return it==db().opt.end()?0:it->second;
}
extern "C" int bw_mm(hipStream_t stream,int m,int n,int k,void*x,void*w,void*y,int solution){
 if(!ctx.open(stream))return -1;
 float a=1,b=0;
 if(!solution)return rocblas_gemm_strided_batched_ex(ctx.h,tr,nt,n,m,k,&a,w,bf,k,n*k,x,bf,k,m*k,&b,y,bf,n,m*n,y,bf,n,m*n,1,fp,rocblas_gemm_algo_standard,0,0);
 return rocblas_gemm_ex(ctx.h,tr,nt,n,m,k,&a,w,bf,k,x,bf,k,&b,y,bf,n,y,bf,n,fp,ind,solution,0);
}
extern "C" int bw_prepare(hipStream_t stream){return ctx.open(stream)?1:0;}
extern "C" int bw_dt12(hipStream_t stream,void*x,void*w,void*y,int solution){
 if(solution<=0 || !ctx.open(stream))return -1;
 float a=1,b=0;
 // Read the first 128 elements of each 160-element row in the X projection.
 return rocblas_gemm_ex(ctx.h,tr,nt,4096,4,128,&a,w,bf,128,x,bf,160,&b,y,bf,4096,y,bf,4096,fp,ind,solution,0);
}
