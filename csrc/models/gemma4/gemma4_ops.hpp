#pragma once

#include "../../execution/submit.hpp"
#include "../../runtime/runtime.hpp"
#include <base/add.h>
#include <base/fused_qk_rms_norm.h>
#include <base/gelu.h>
#include <base/gelu_tanh_and_mul.h>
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

inline infinilm::runtime::Tensor gemma4_add_alpha(infinilm::runtime::Runtime &runtime,
                                                  const infinilm::runtime::Tensor &a,
                                                  const infinilm::runtime::Tensor &b,
                                                  double alpha) {
    auto out = infinilm::runtime::Tensor::empty(runtime, a->shape(), a->dtype());
    gemma4_op_checked("AddAlpha", [&] {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, alpha, out);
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

// Applies RMSNorm to a rank-3 [tokens, heads, dim] tensor directly without
// copying strided token/head views (e.g., slices from fused QKV projection).
inline infinilm::runtime::Tensor gemma4_rms_norm_3d(infinilm::runtime::Runtime &runtime,
                                                    const infinilm::runtime::Tensor &input,
                                                    const infinilm::runtime::Tensor &weight,
                                                    float eps) {
    auto in = (input->ndim() == 3 && input->stride(2) == 1) ? input : input->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, in->shape(), in->dtype());
    gemma4_op_checked("RmsNorm3d", [&] {
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            in, weight, eps, out);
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


inline infinilm::runtime::Tensor gemma4_gelu_tanh_and_mul(infinilm::runtime::Runtime &runtime,
                                                          const infinilm::runtime::Tensor &gate,
                                                          const infinilm::runtime::Tensor &up) {
    auto g_c = gate->is_contiguous() ? gate : gate->contiguous(runtime);
    auto u_c = up->is_contiguous() ? up : up->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, g_c->shape(), g_c->dtype());
    gemma4_op_checked("GeluTanhAndMulBinary", [&] {
        infinilm::execution::submit<infini::ops::GeluTanhAndMul>(
            runtime, infini::ops::GeluTanhAndMul::DefaultConfig(runtime.device().type()),
            g_c, u_c, out);
    });
    return out;
}

inline infinilm::runtime::Tensor gemma4_gelu_tanh_and_mul(infinilm::runtime::Runtime &runtime,
                                                          const infinilm::runtime::Tensor &input) {
    auto out_shape = input->shape();
    if (out_shape.empty() || out_shape.back() % 2 != 0) {
        throw std::invalid_argument("Gemma4 GeluTanhAndMul requires an even last dimension");
    }
    out_shape.back() /= 2;
    auto contiguous = input->is_contiguous() ? input : input->contiguous(runtime);
    auto out = infinilm::runtime::Tensor::empty(runtime, out_shape, contiguous->dtype());
    gemma4_op_checked("GeluTanhAndMul", [&] {
        infinilm::execution::submit<infini::ops::GeluTanhAndMul>(
            runtime, infini::ops::GeluTanhAndMul::DefaultConfig(runtime.device().type()),
            contiguous, out);
    });
    return out;
}

inline std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
gemma4_fused_qk_rms_norm(infinilm::runtime::Runtime &runtime,
                         const infinilm::runtime::Tensor &q,
                         const infinilm::runtime::Tensor &k,
                         const infinilm::runtime::Tensor &q_weight,
                         const infinilm::runtime::Tensor &k_weight,
                         float eps) {
    auto q_in = (q->ndim() == 3 && q->stride(2) == 1) ? q : q->contiguous(runtime);
    auto k_in = (k->ndim() == 3 && k->stride(2) == 1) ? k : k->contiguous(runtime);
    auto q_out = infinilm::runtime::Tensor::empty(runtime, q_in->shape(), q_in->dtype());
    auto k_out = infinilm::runtime::Tensor::empty(runtime, k_in->shape(), k_in->dtype());
    gemma4_op_checked("FusedQkRmsNorm", [&] {
        infinilm::execution::submit<infini::ops::FusedQkRmsNorm>(
            runtime, infini::ops::FusedQkRmsNorm::DefaultConfig(runtime.device().type()),
            q_in, k_in, q_weight, k_weight, eps, q_out, k_out);
    });
    return {q_out, k_out};
}

} // namespace infinilm::models::gemma4
