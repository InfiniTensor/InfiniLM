#pragma once

#include "execution/submit.hpp"
#include "execution/tensor_expressions.hpp"
#include "runtime/runtime.hpp"
#include "weights/weights.hpp"

#include <base/grouped_int8_scaled_mm.h>
#include <base/i8_gemm.h>
#include <base/smooth_quant_int8.h>
#include <optional>
#include <tuple>

namespace infinilm::models::deepseek_v4 {

using runtime::DataType;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;
using weights::ModelWeights;
using weights::Weight;

constexpr auto kActivation = DataType::kBFloat16;
constexpr auto kScale = DataType::kFloat32;

template <class Op, class... Args>
void run(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, Op::DefaultConfig(runtime.device().type()), args...);
}

inline Tensor empty(Runtime &runtime, const Shape &shape, DataType dtype = kActivation) {
    return Tensor::empty(runtime, shape, dtype);
}

inline Tensor pack_gate_up(Runtime &runtime, const Tensor &gate, const Tensor &up) {
    const auto rows = gate->size(0), width = gate->size(1);
    auto both = empty(runtime, {rows, 2 * width});
    both->narrow({{1, 0, width}})->copy_from(runtime, gate);
    both->narrow({{1, width, width}})->copy_from(runtime, up);
    return both;
}

class SmoothProjection final : public ModelWeights {
public:
    SmoothProjection(Runtime &runtime, size_t input, size_t output,
                     int axis, size_t rank, size_t ranks)
        : data_(bind_weight("qweight", Weight(runtime,
                                              {output, input},
                                              DataType::kInt8, axis < 0 ? 0 : axis,
                                              axis < 0 ? 0 : rank, axis < 0 ? 1 : ranks))),
          scale_(bind_weight("per_channel_scale", Weight(runtime, {output}, kScale,
                                                         0, axis == 0 ? rank : 0, axis == 0 ? ranks : 1))),
          smooth_(bind_weight("smooth", Weight(runtime, {input}, kActivation,
                                               0, axis == 1 ? rank : 0, axis == 1 ? ranks : 1))) {}

    Tensor forward(Runtime &runtime, const Tensor &input,
                   std::optional<double> swiglu = std::nullopt) const {
        const auto rows = input->size(0), k = data_->size(1), n = data_->size(0);
        auto xq = empty(runtime, {rows, k}, DataType::kInt8);
        auto scale = empty(runtime, {rows}, kScale);
        auto result = empty(runtime, {rows, n});
        const std::optional<Tensor> none;
        run<infini::ops::SmoothQuantInt8>(
            runtime, input, smooth_->view({1, k}), none, swiglu,
            none, xq, scale);
        if (runtime.device().type() == runtime::Device::Type::kCambricon && rows <= 16) {
            execution::submit<infini::ops::I8Gemm, true>(
                runtime, infini::ops::I8Gemm::DefaultConfig(runtime.device().type()), result, xq, scale->view({rows, 1}), data_->permute({1, 0}),
                scale_->view({n, 1}), none);
        } else {
            run<infini::ops::GroupedInt8ScaledMm>(
                runtime, xq, data_->view({1, n, k}), scale, scale_->view({1, n}),
                none, result);
        }
        return result;
    }

private:
    Tensor data_, scale_, smooth_;
};

class PackedProjection final {
public:
    PackedProjection(Runtime &runtime, size_t experts, size_t input, size_t output)
        : data(empty(runtime, {experts, output, input}, DataType::kInt8)),
          scale(empty(runtime, {experts, output}, kScale)),
          smooth(empty(runtime, {experts, input})) {}

    Tensor forward(Runtime &runtime, const Tensor &input, const std::optional<Tensor> &offsets, int64_t max_m,
                   std::optional<double> swiglu = std::nullopt,
                   const std::optional<Tensor> &routing_weights = std::nullopt) const {
        const auto rows = input->size(0), k = data->size(2), n = data->size(1);
        auto xq = empty(runtime, {rows, k}, DataType::kInt8);
        auto xs = empty(runtime, {rows}, kScale);
        auto result = empty(runtime, {rows, n});
        run<infini::ops::SmoothQuantInt8>(
            runtime, input, smooth, offsets, swiglu,
            routing_weights, xq, xs);
        if (!offsets && runtime.device().type() == runtime::Device::Type::kCambricon && rows <= 16) {
            execution::submit<infini::ops::I8Gemm, true>(
                runtime, infini::ops::I8Gemm::DefaultConfig(runtime.device().type()), result, xq, xs->view({rows, 1}),
                data->view({n, k})->permute({1, 0}), scale->view({n, 1}), std::optional<Tensor>{});
        } else {
            run<infini::ops::GroupedInt8ScaledMm>(
                runtime, xq, data, xs, scale, offsets, std::optional<int64_t>{max_m}, result);
        }
        return result;
    }

    Tensor data, scale, smooth;
};

} // namespace infinilm::models::deepseek_v4
