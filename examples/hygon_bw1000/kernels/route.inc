extern "C" void bw_topk(int d,void*stream,long m,long n,long k,void*l,void*s,void*i,void*tmp,int norm){
    c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal((hipStream_t)stream,d));
    c10::InferenceMode guard;
    static const auto op=c10::Dispatcher::singleton().findSchemaOrThrow("_moe_C::topk_softmax","");
    std::vector<c10::IValue> st{view(s,{m,k},d,at::kFloat),view(i,{m,k},d,at::kInt),view(tmp,{m,k},d,at::kInt),view(l,{m,n},d),bool(norm),c10::IValue(),c10::IValue()};
    op.callBoxed(&st);
}
