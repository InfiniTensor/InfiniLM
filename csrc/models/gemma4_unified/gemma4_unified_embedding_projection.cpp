#include "gemma4_unified_embedding_projection.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <vector>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// Weight-free RMSNorm (HF with_scale=False): RmsNorm op with an all-ones
// weight (an internal constant, not bound).
Tensor make_ones_1d(Runtime &runtime, size_t width, const DataType &dtype) {
    auto device_tensor = Tensor::empty(runtime, {width}, dtype);
    const auto cpu_device = Device(Device::Type::kCpu, 0);
    try {
        if (dtype == DataType::kFloat32) {
            std::vector<float> ones(width, 1.0f);
            auto host = Tensor::from_blob(ones.data(), {width}, dtype, cpu_device);
            device_tensor->copy_from(runtime, host);
        } else if (dtype == DataType::kBFloat16) {
            std::vector<bf16_t> ones(width, ::utils::cast<bf16_t, float>(1.0f));
            auto host = Tensor::from_blob(ones.data(), {width}, dtype, cpu_device);
            device_tensor->copy_from(runtime, host);
        } else if (dtype == DataType::kFloat16) {
            std::vector<fp16_t> ones(width, ::utils::cast<fp16_t, float>(1.0f));
            auto host = Tensor::from_blob(ones.data(), {width}, dtype, cpu_device);
            device_tensor->copy_from(runtime, host);
        } else {
            throw std::runtime_error("gemma4_unified: unsupported dtype for scale-free RMSNorm");
        }
        runtime.syncStream();
    } catch (...) {
        if (runtime.device().type() != Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
    return device_tensor;
}

} // namespace

Gemma4EmbeddingProjection::Gemma4EmbeddingProjection(
    infinilm::runtime::Runtime &runtime,
    size_t in_dim,
    size_t out_dim,
    double rms_norm_eps,
    const infinilm::runtime::DataType &dtype)
    : in_dim_(in_dim), out_dim_(out_dim), rms_norm_eps_(rms_norm_eps) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Gemma4EmbeddingProjection construction requires eager Runtime");
    }
    if (!in_dim_ || !out_dim_ || !(rms_norm_eps_ > 0.0)) {
        throw std::invalid_argument("gemma4_unified embedding projection requires positive dims/eps");
    }
    try {
        embedding_projection_ = this->bind_child(
            "embedding_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, in_dim_, out_dim_, false, dtype));
        pre_norm_ones_ = make_ones_1d(runtime, in_dim_, dtype);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4EmbeddingProjection::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x) const {
    runtime.assertOwnerThread();
    if (x->ndim() != 2 || x->size(1) != in_dim_) {
        throw std::invalid_argument(
            "gemma4_unified embedding projection expects [*, in_dim] with the last dim == in_dim");
    }
    // Weight-free RMSNorm (eps = the multimodal config's rms_norm_eps).
    auto normed = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, pre_norm_ones_, static_cast<float>(rms_norm_eps_), normed);
    INFINILM_TRACE_OP(RMSNorm, normed);
    auto linear_input = normed; // linear forward takes a non-const ref
    return embedding_projection_->forward(runtime, linear_input);
}

} // namespace infinilm::models::gemma4_unified
