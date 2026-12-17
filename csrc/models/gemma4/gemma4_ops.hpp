#pragma once

#include "../../execution/submit.hpp"
#include "../../runtime/runtime.hpp"
#include <base/add.h>
#include <base/gelu.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/tanh.h>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {

template <typename Fn>
void gemma4_op_checked(const char *name, Fn &&fn) {
    try {
        fn();
    } catch (const std::exception &e) {
        throw std::runtime_error(std::string("Gemma4 ") + name + " op failed: " + e.what());
    }
}

inline infinilm::runtime::Tensor gemma4_add(infinilm::runtime::Runtime &runtime,
                                            const infinilm::runtime::Tensor &a,
                                            const infinilm::runtime::Tensor &b) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    gemma4_op_checked("Add", [&] {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_mul_scalar(infinilm::runtime::Runtime &runtime,
                                                   const infinilm::runtime::Tensor &input,
                                                   double alpha) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("MulScalar", [&] {
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), input, alpha, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_mul_tensor(infinilm::runtime::Runtime &runtime,
                                                   const infinilm::runtime::Tensor &input,
                                                   const infinilm::runtime::Tensor &other) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("MulTensor", [&] {
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), input, other, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_gelu_tanh(infinilm::runtime::Runtime &runtime,
                                                  const infinilm::runtime::Tensor &input) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("Gelu", [&] {
        infinilm::execution::submit<infini::ops::Gelu>(
            runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()), input, std::string{"tanh"}, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_tanh(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &input) {
    auto out = infinilm::runtime::Tensor::empty(runtime, input->shape(), input->dtype());
    gemma4_op_checked("Tanh", [&] {
        infinilm::execution::submit<infini::ops::Tanh>(
            runtime, infini::ops::Tanh::DefaultConfig(runtime.device().type()), input, out);
    });
    return out;
}

// Applies RMSNorm to the last dimension of an arbitrary-rank contiguous view.
// Native providers consume 2D/3D inputs, so leading dimensions are flattened.
inline infinilm::runtime::Tensor gemma4_rms_norm_raw(infinilm::runtime::Runtime &runtime,
                                                     const infinilm::runtime::Tensor &input,
                                                     const infinilm::runtime::Tensor &weight,
                                                     float eps) {
    const auto shape = input->shape();
    if (shape.empty()) {
        throw std::invalid_argument("Gemma4 RMSNorm requires a non-scalar input");
    }
    const size_t dim = shape.back();
    const auto contiguous = input->is_contiguous() ? input : input->contiguous(runtime);
    const auto flat = contiguous->view({contiguous->numel() / dim, dim});
    auto out = infinilm::runtime::Tensor::empty(runtime, flat->shape(), flat->dtype());
    gemma4_op_checked("RmsNorm", [&] {
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            flat, weight, eps, out);
    });
    return out->view(shape);
}

} // namespace infinilm::models::gemma4
