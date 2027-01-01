extern "C" void bw_align(void *stream,int d,int m,void *ids,void *sorted,void *ex,void *total){
    c10::cuda::CUDAStreamGuard sg(c10::cuda::getStreamFromExternal((hipStream_t)stream,d));
    c10::InferenceMode guard;
    static const auto op=c10::Dispatcher::singleton().findSchemaOrThrow("_moe_C::moe_align_block_size","");
    std::vector<c10::IValue> st{view(ids,{m,8},d,at::kInt),int64_t(128),int64_t(16),
        view(sorted,{m*8*16},d,at::kInt),view(ex,{m*8},d,at::kInt),view(total,{1},d,at::kInt),c10::IValue()};
    op.callBoxed(&st);
}
