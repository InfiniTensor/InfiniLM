#include "gemma4_unified_norm.hpp"
#include "runtime/runtime.hpp"

#include <cmath>
#include <exception>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

using infinilm::runtime::DataType;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4RMSNorm::Gemma4RMSNorm(Runtime &runtime, size_t normalized_shape,
                             double eps, const DataType &dtype, bool with_scale)
    : normalized_shape_(normalized_shape), eps_(eps), with_scale_(with_scale) {
    runtime.assertOwnerThread();
    if (!normalized_shape || !std::isfinite(eps) || eps <= 0.0) {
        throw std::invalid_argument("Gemma4RMSNorm requires positive shape and finite eps");
    }
    try {
        // Scale-less norms (V-norm, multimodal pre-norm) use an all-ones weight.
        ones_ = Tensor::empty(runtime, {normalized_shape_}, dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            ones_, 1.0, ones_);
        if (with_scale_) {
            weight_ = infinilm::weights::Weight(runtime, {normalized_shape_}, dtype);
            this->bind_weight("weight", weight_);
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

Tensor Gemma4RMSNorm::forward(Runtime &runtime, const Tensor &x) const {
    const Tensor &scale = with_scale_ ? weight_.tensor() : ones_;
    auto y = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, scale, static_cast<float>(eps_), y);
    INFINILM_TRACE_OP(RMSNorm, y);
    return y;
}

} // namespace infinilm::models::gemma4_unified
