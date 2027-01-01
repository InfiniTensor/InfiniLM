#include "layers/bw_ops.hpp"
#pragma once

#include "../../execution/submit.hpp"
#include <base/fill.h>
#include <base/gemm.h>
#include <base/matmul_weight_nz.h>
#include <base/mul.h>
#include <optional>
#include <stdexcept>

namespace infinilm::layers::linear {

// Dense-layer policy: weight layout, output dtype, and bias composition.
// Ops owns GEMM/Add mathematics, dispatch, precision, and workspace.
inline infinilm::runtime::DataType resolve_output_dtype(
    const infinilm::runtime::Device &device, infinilm::runtime::DataType input_dtype,
    infinilm::runtime::DataType weight_dtype, bool has_bias,
    std::optional<infinilm::runtime::DataType> output_dtype) {
    if (weight_dtype != input_dtype) {
        throw std::invalid_argument("linear input and weight dtypes differ");
    }
    const auto resolved = output_dtype.value_or(input_dtype);
    return resolved;
}

inline void validate_projection(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight, const std::optional<infinilm::runtime::Tensor> &bias,
    infinilm::runtime::DataType output_dtype, bool packed) {
    runtime.assertOwnerThread();
    if (!input || !weight || (bias && !*bias)) {
        throw std::invalid_argument("linear tensors must be nonnull");
    }
    if (input->ndim() == 0 || weight->ndim() != 2) {
        throw std::invalid_argument("linear requires non-scalar input and a matrix weight");
    }
    if (input->shape().back() != weight->size(packed ? 0 : 1) || input->device() != runtime.device() || weight->device() != runtime.device()) {
        throw std::invalid_argument("linear views or runtime do not match");
    }
    (void)resolve_output_dtype(runtime.device(), input->dtype(), weight->dtype(),
                               bias.has_value(), output_dtype);
    if (bias && ((*bias)->ndim() != 1 || (*bias)->size(0) != weight->size(packed ? 1 : 0) || (*bias)->dtype() != output_dtype || (*bias)->device() != runtime.device())) {
        throw std::invalid_argument("linear bias must match output features, dtype and device");
    }
}

// A layer combination, with an optional caller-provided output for router/
// Python inplace consumers. Packed weights retain their existing [IC, OC] view.
inline infinilm::runtime::Tensor dense_projection(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight, const std::optional<infinilm::runtime::Tensor> &bias,
    float alpha = 1.0F, std::optional<infinilm::runtime::DataType> output_dtype = std::nullopt,
    bool packed = false, infinilm::runtime::Tensor output = {}) {
    const auto dtype = output ? output->dtype() : output_dtype.value_or(input ? input->dtype() : infinilm::runtime::DataType::kFloat32);
    validate_projection(runtime, input, weight, bias, dtype, packed);
    auto shape = input->shape();
    shape.back() = weight->size(packed ? 1 : 0);
    if (output && (output->shape() != shape || output->device() != runtime.device())) {
        throw std::invalid_argument("linear views or runtime do not match");
    }
    if (!output) {
        output = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    }
    const auto packed_weight = packed ? weight : weight->permute({1, 0});
    infinilm::runtime::Size rows = 1;
    for (size_t dim = 0; dim + 1 < input->ndim(); ++dim) {
        rows *= input->size(dim);
    }
    const auto input_view = input->view({rows, packed_weight->size(0)});
    auto output_view = output->view({rows, packed_weight->size(1)});
    const auto device = runtime.device().type();
    // Qwen3-MoE TP8: keep BF16 prefill projection geometry independent
    // of the number of packed prompts. Uses the existing rank-local handle.
    if (device == infinilm::runtime::Device::Type::kHygon && rows >= 128 &&
        rows <= 4096 && !packed && !bias && alpha == 1.0f &&
        dtype == infinilm::runtime::DataType::kBFloat16 && input->dtype() == dtype &&
        weight->is_contiguous() && input_view->is_contiguous() && output_view->is_contiguous() &&
        !runtime.isGraphRecording() && std::getenv("BW_ROW_TILE6")) {
        const int n = weight->size(0), k = weight->size(1);
        if ((n==2048 && k==512) || ((n==128 || n==768) && k==2048)) {
            using Run=int(*)(void*,int,int,int,void*,void*,void*,int);
            static Run run=reinterpret_cast<Run>(dlsym(RTLD_DEFAULT,"bw_mm"));
            if (!run) throw std::runtime_error("Missing BW_ROW_TILE6 provider");
            constexpr int tile=128;
            auto tile_input=input_view, tile_weight=weight;
            auto x = reinterpret_cast<unsigned short*>(tile_input->data());
            auto y = reinterpret_cast<unsigned short*>(output_view->data());
            for (size_t off=0; off<rows; off+=tile) {
                const int m=(rows-off<tile) ? int(rows-off) : tile;
                if (run(reinterpret_cast<void*>(runtime.stream()),m,n,k,x+off*k,
                        tile_weight->data(),y+off*n,0))
                    throw std::runtime_error("BW_ROW_TILE6 projection failed");
            }
            static thread_local bool logged=false;
            if (!logged) {
                std::fprintf(stderr,"BW_ROW_TILE6 rows=%zu tile=%d\n",size_t(rows),tile);
                logged=true;
            }
            return output;
        }
    }
    if (std::getenv("BW_PLAN") && device==infinilm::runtime::Device::Type::kHygon && !packed &&
        rows>0 && rows<=16 && input->dtype()==infinilm::runtime::DataType::kBFloat16 && dtype==input->dtype()
        && weight->is_contiguous() && input_view->is_contiguous() && output_view->is_contiguous() && alpha==1.0f) {
        using namespace infinilm::runtime;
        using namespace infinilm::execution::graph;
        using Choose=int(*)(int,int,int);
        using Run=int(*)(void*,int,int,int,void*,void*,void*,int);
        static Choose choose=reinterpret_cast<Choose>(dlsym(RTLD_DEFAULT,"bw_choose"));
        static Run run=reinterpret_cast<Run>(dlsym(RTLD_DEFAULT,"bw_mm"));
        const int m=rows,n=weight->size(0),k=weight->size(1);
        const int index=(choose && run)?choose(m,n,k):0;
        if (index>0) {
            using Init=int(*)(void*);
            static Init init=reinterpret_cast<Init>(dlsym(RTLD_DEFAULT,"bw_prepare"));
            if(!init || !init(reinterpret_cast<void*>(runtime.stream()))) throw std::runtime_error("BW_PLAN init failed");
            // Create the rank-local handle outside capture. The same worker owns replay.
            auto call=[&runtime,m,n,k,index](Tensor a,Tensor b,Tensor c) {
                int rc=run(reinterpret_cast<void*>(runtime.stream()),m,n,k,a->data(),b->data(),c->data(),index);
                if(rc)throw std::runtime_error("BW_PLAN failed to launch tuned projection");
                static thread_local bool seen=false;
                if(!seen){fprintf(stderr,"BW_PLAN m=%d n=%d k=%d index=%d\n",m,n,k,index);seen=true;}
            };
            if(runtime.isGraphRecording()){
                GraphTensor a(runtime,input_view),b(runtime,weight),c(runtime,output_view);
                runtime.addGraphOperator(std::make_shared<RecordedCall>([=]()mutable{call(a,b,c);},true,false));
            } else call(input_view,weight,output_view);
            if (bias) infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(device), output_view, *bias, output_view);
            return output;
        }
    }
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(device), input_view, packed_weight,
        std::optional<infinilm::runtime::Tensor>{}, std::optional<float>{alpha},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, output_view);
    INFINILM_TRACE_OP(Gemm, output_view);
    // Text/image prefill, after the same rounded BF16 projection. Never
    // bypass the recorder or select this for decode/non-contiguous views.
    if (bias && device == infinilm::runtime::Device::Type::kHygon && rows >= 64 &&
        rows <= 65536 && output_view->size(1) == 4608 &&
        output_view->dtype() == infinilm::runtime::DataType::kBFloat16 &&
        output_view->is_contiguous() && (*bias)->is_contiguous() &&
        !runtime.isGraphRecording() && std::getenv("BW_BIAS4")) {
        using Add = int(*)(void*, int, void*, const void*);
        static auto add = reinterpret_cast<Add>(dlsym(RTLD_DEFAULT, "bw_bias4"));
        if (add && add(reinterpret_cast<void*>(runtime.stream()), int(rows),
                       output_view->data(), (*bias)->data()) == 0) {
            static thread_local bool seen = false;
            if (!seen) { fprintf(stderr, "BW_BIAS4 rows=%d\n", int(rows)); seen = true; }
            return output;
        }
    }
    if (bias) {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(device), output_view, *bias, output_view);
        INFINILM_TRACE_OP(Add, output_view);
    }
    return output;
}

// NZ weights retain the same logical [IC, OC] contract as packed ND weights.
// aclnnMatmulWeightNz has no alpha parameter; preserve scaled-linear semantics
// with Fill+Mul instead of excluding those layers from NZ loading.
inline infinilm::runtime::Tensor dense_projection_nz(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &input,
    const infinilm::runtime::Tensor &weight, const std::optional<infinilm::runtime::Tensor> &bias,
    float alpha = 1.0F, std::optional<infinilm::runtime::DataType> output_dtype = std::nullopt) {
    const auto dtype = output_dtype.value_or(input->dtype());
    validate_projection(runtime, input, weight, bias, dtype, true);
    auto shape = input->shape();
    shape.back() = weight->size(1);
    auto output = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    infinilm::runtime::Size rows = 1;
    for (size_t dim = 0; dim + 1 < input->ndim(); ++dim) {
        rows *= input->size(dim);
    }
    const auto input_view = input->view({rows, weight->size(0)});
    auto output_view = output->view({rows, weight->size(1)});
    const auto device = runtime.device().type();
    infinilm::execution::submit<infini::ops::MatmulWeightNz>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::MatmulWeightNz::DefaultConfig(device), input_view, weight, output_view);
    INFINILM_TRACE_OP(MatmulWeightNz, output_view);
    if (alpha != 1.0F) {
        auto scale = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(device), scale, static_cast<double>(alpha), scale);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Mul::DefaultConfig(device), output, scale, output);
    }
    if (bias) {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(device), output, *bias, output);
        INFINILM_TRACE_OP(Add, output);
    }
    return output;
}

} // namespace infinilm::layers::linear
