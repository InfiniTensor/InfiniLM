#include <cublasLt.h>
#include <cuda_runtime.h>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <array>
#include <cassert>

int main() {
  cublasLtHandle_t h;
  cublasLtCreate(&h);
  cublasLtMatmulDesc_t op;
  cublasLtMatmulDescCreate(&op,CUBLAS_COMPUTE_32F,CUDA_R_32F);
  cublasOperation_t trans=CUBLAS_OP_T;
  cublasLtMatmulDescSetAttribute(op,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans));
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  void *a,*b,*c,*work;
  size_t bytes=32<<20;
  cudaMalloc(&work,bytes);
  cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&bytes,sizeof(bytes));
  for(auto p:{&a,&b,&c}){
    cudaMalloc(p,1200ul<<20);
    cudaMemset(*p,59,1200ul<<20);
  }
  float alpha=1,beta=0;
  cudaEvent_t start,end;
  cudaEventCreate(&start);
  cudaEventCreate(&end);
  for(int m:{8,4096,1148}){
    for(auto shape:std::vector<std::array<int,2>>{{37888,3584},{3584,18944},{4608,3584},{3584,3584},{151936,3584},{12288,2048},{2048,6144},{4096,2048},{2048,2048}}){
      int n=shape[0], k=shape[1];
      if(m>8 && n>40000) continue;
      cublasLtMatrixLayout_t A,B,C;
      cublasLtMatrixLayoutCreate(&A,CUDA_R_16BF,k,n,k);
      cublasLtMatrixLayoutCreate(&B,CUDA_R_16BF,k,m,k);
      cublasLtMatrixLayoutCreate(&C,CUDA_R_16BF,n,m,n);
      cublasLtMatmulHeuristicResult_t alg[40];
      int count=0;
      cublasLtMatmulAlgoGetHeuristic(h,op,A,B,C,C,pref,40,alg,&count);
      float best=1e9,base=0;
      int win=-1;
      for(int i=0;i<count;i++){
        if(alg[i].state) continue;
        int reps=m<=8?30:5;
        auto run=[&](int j){return cublasLtMatmul(h,op,&alpha,(char*)a+(m==8 && n<40000 ? (j%4)*280*1024*1024:0),A,(char*)b+(m<=8?j*1048576:0),B,&beta,c,C,c,C,&alg[i].algo,work,bytes,0);};
        if(run(0)) continue;
        cudaEventRecord(start);
        for(int j=0;j<reps;j++) run(j);
        cudaEventRecord(end);
        cudaEventSynchronize(end);
        float ms;
        cudaEventElapsedTime(&ms,start,end);
        ms*=1000/reps;
        if(!i) base=ms;
        printf("algo %d %d %d %d %lu %.2f\n",m,n,k,i,alg[i].workspaceSize,ms);
        if(ms<best){best=ms;win=i;}
      }
      printf("%d %d %d count=%d base=%.1f win=%d best=%.1f\n",m,n,k,count,base,win,best);
      fflush(stdout);
      cublasLtMatrixLayoutDestroy(A);
      cublasLtMatrixLayoutDestroy(B);
      cublasLtMatrixLayoutDestroy(C);
    }
  }
}
