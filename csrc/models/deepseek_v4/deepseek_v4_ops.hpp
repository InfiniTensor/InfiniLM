#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include <base/peer_vocab_select_infinilm.h>
#include <cmath>

namespace infinilm::models::deepseek_v4 {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;

inline Tensor cast(Runtime &runtime, const Tensor &x, DataType dtype) {
    if (x->dtype() == dtype) {
        return x;
    }
    auto out = Tensor::empty(runtime, x->shape(), dtype);
    execution::submit<infini::ops::Cast>(runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()), x, out);
    return out;
}

inline Tensor project(Runtime &runtime, const Tensor &x, const Tensor &weight) {
    constexpr size_t kMateGemmImplementation = 16;
    auto out = Tensor::empty(runtime, {x->size(0), weight->size(0)}, DataType::kFloat32);
    auto config = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    config.set_implementation_index(kMateGemmImplementation);
    execution::submit<infini::ops::Gemm>(runtime, config, x, weight, std::optional<Tensor>{},
                                         std::optional<float>{1}, std::optional<float>{0},
                                         std::optional<int>{0}, std::optional<int>{1}, out);
    return out;
}

inline Tensor norm(Runtime &runtime, const Tensor &x, const Tensor &weight, double eps) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    execution::submit<infini::ops::RmsNorm>(runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
                                            x, cast(runtime, weight, x->dtype()), static_cast<float>(eps), out);
    return out;
}

inline void copy(Runtime &runtime, const Tensor &src, Tensor dst) {
    execution::submit<infini::ops::Copy>(runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()), src, false, dst);
}

inline void fill(Runtime &runtime, Tensor out, double value) {
    execution::submit<infini::ops::Fill>(runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()), out, value, out);
}

inline Tensor gather_logits(Runtime &runtime, const Tensor &local, const engine::distributed::RankInfo &rank) {
    if (rank.tp_size == 1) {
        return local;
    }
    const auto width = local->size(2);
    auto logits = Tensor::empty(runtime, {local->size(0), local->size(1), width * rank.tp_size}, local->dtype());
    fill(runtime, logits, 0);
    copy(runtime, local, logits->narrow({{2, width * rank.tp_rank, width}}));
    engine::distributed::allreduce_(runtime, logits, logits, infinicclSum, rank.comm);
    return logits;
}

inline Tensor greedy_tokens(Runtime &runtime, const Tensor &logits, const engine::distributed::RankInfo &rank,
                            const Tensor &peer_signals = {}) {
    auto tokens = Tensor::empty(runtime, {logits->size(0), logits->size(1)}, DataType::kInt64);
    const auto rows = tokens->numel(), width = logits->size(2);
    const auto local = logits->view({rows, width});
    const auto type = runtime.device().type();
    execution::submit<infini::ops::Argmax>(runtime, infini::ops::Argmax::DefaultConfig(type),
                                           local, std::optional<int64_t>{1}, false, tokens->view({rows}));
    if (rank.tp_size > 1) {
        using Op = infini::ops::VocabParallelArgmaxInfinilm;
        auto candidates = Tensor::empty(runtime, {rows, static_cast<size_t>(rank.tp_size), 2}, DataType::kFloat32);
        execution::submit<Op>(runtime, Op::DefaultConfig(type), local, tokens, static_cast<int64_t>(rank.tp_rank), candidates);
        if (peer_signals && runtime.isGraphRecording() && rows <= 32) {
            using Select = infini::ops::PeerVocabSelectInfinilm;
            execution::submit<Select>(runtime, execution::RecordingPolicy::DeviceOnly, Select::DefaultConfig(type),
                                      candidates, static_cast<int64_t>(width), peer_signals, rank.atomic_peer_group,
                                      static_cast<int64_t>(rank.tp_rank), tokens);
            return tokens;
        }
        engine::distributed::allreduce_(runtime, candidates, candidates, infinicclSum, rank.comm);
        execution::submit<Op>(runtime, Op::DefaultConfig(type), candidates, static_cast<int64_t>(width), tokens);
    }
    return tokens;
}

inline void rope(Runtime &runtime, Tensor x, const Tensor &positions, const Tensor &table,
                 std::optional<Tensor> key = std::nullopt) {
    execution::submit<infini::ops::RotaryEmbedding>(runtime, infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
                                                    positions, x, key, table,
                                                    static_cast<int64_t>(x->shape().back()), false,
                                                    static_cast<int64_t>(x->shape().back() - table->size(1)), false);
}

inline void qdq(Runtime &runtime, Tensor x) {
    auto values = x->narrow({{x->ndim() - 1, 0, x->shape().back() - 64}});
    auto contiguous = values->contiguous(runtime);
    execution::submit<infini::ops::BlockQuantDequant>(runtime, infini::ops::BlockQuantDequant::DefaultConfig(runtime.device().type()),
                                                      contiguous, std::string("e4m3"), int64_t{64}, contiguous);
    copy(runtime, contiguous, values);
}
} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_FULL_INT8)
#pragma once

#include "execution/submit.hpp"
#include "execution/tensor_expressions.hpp"
#include "runtime/runtime.hpp"
#include "weights/weights.hpp"

#include <base/grouped_int8_scaled_mm.h>
#include <base/i8_gemm.h>
#include <base/smooth_quant_int8.h>
#include <cstdint>
#include <cstring>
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

// Only inspect immutable BF16 weight data during loading, before graph capture.
inline bool unit_smoothing(const Tensor &host) {
    constexpr uint16_t one = 0x3f80;
    const auto *bytes = host->data();
    for (size_t i = 0; i < host->nbytes(); i += sizeof(one)) {
        if (std::memcmp(bytes + i, &one, sizeof(one)) != 0) {
            return false;
        }
    }
    return true;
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

    void process_weights_after_loading(Runtime &runtime, bool) override {
        const auto host = smooth_->to(runtime, runtime::Device{runtime::Device::Type::kCpu});
        runtime.syncStream();
        unit_ = unit_smoothing(host);
    }

    Tensor forward(Runtime &runtime, const Tensor &input,
                   std::optional<double> swiglu = std::nullopt) const {
        const auto rows = input->size(0), k = data_->size(1), n = data_->size(0);
        auto xq = empty(runtime, {rows, k}, DataType::kInt8);
        auto scale = empty(runtime, {rows}, kScale);
        auto result = empty(runtime, {rows, n});
        const std::optional<Tensor> none;
        run<infini::ops::SmoothQuantInt8>(
            runtime, input, unit_ ? none : std::optional<Tensor>{smooth_->view({1, k})}, none, swiglu,
            none, xq, scale);
        if (rows <= 64 && !infini::ops::I8Gemm::active_implementation_indices(runtime.device().type()).empty()) {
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
    bool unit_ = false;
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
            runtime, input, unit ? std::nullopt : std::optional<Tensor>{smooth}, offsets, swiglu,
            routing_weights, xq, xs);
        if (!offsets && rows <= 64 && !infini::ops::I8Gemm::active_implementation_indices(runtime.device().type()).empty()) {
            execution::submit<infini::ops::I8Gemm, true>(
                runtime, infini::ops::I8Gemm::DefaultConfig(runtime.device().type()), result, xq, xs->view({rows, 1}),
                data->view({n, k})->permute({1, 0}), scale->view({n, 1}), std::optional<Tensor>{});
        } else {
            run<infini::ops::GroupedInt8ScaledMm>(
                runtime, xq, data, xs, scale, offsets, std::optional<int64_t>{max_m}, result);
        }
        return result;
    }

    bool unit = false;
    Tensor data, scale, smooth;
};

} // namespace infinilm::models::deepseek_v4
#endif
