#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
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

inline Tensor greedy_tokens(Runtime &runtime, const Tensor &logits, const engine::distributed::RankInfo &rank) {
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
