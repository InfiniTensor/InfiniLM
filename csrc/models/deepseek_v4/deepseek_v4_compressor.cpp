#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_compressor.hpp"
#include "deepseek_v4_ops.hpp"

namespace infinilm::models::deepseek_v4 {
DeepseekV4Compressor::DeepseekV4Compressor(Runtime &runtime, const config::ModelConfig &config, size_t ratio, size_t dim,
                                           const Tensor &projection, bool indexer)
    : ratio_(ratio), dim_(dim), eps_(config.get<double>("rms_norm_eps")), indexer_(indexer) {
    const auto width = projection->size(0) / 2;
    bind_weight("wkv.weight", weights::Weight(projection->narrow({{0, 0, width}})));
    bind_weight("wgate.weight", weights::Weight(projection->narrow({{0, width, width}})));
    ape_ = bind_weight("ape", weights::Weight(runtime, {ratio, width}, DataType::kFloat32));
    norm_ = bind_weight("norm.weight", weights::Weight(runtime, {dim}, DataType::kBFloat16));
}

void DeepseekV4Compressor::process_weights_after_loading(Runtime &runtime, bool /*pre_transpose*/) {
    if (indexer_) {
        norm_fp32_ = cast(runtime, norm_, DataType::kFloat32);
    }
}

Tensor DeepseekV4Compressor::forward(Runtime &runtime, const std::vector<Tensor> &projected,
                                     const std::vector<size_t> &starts,
                                     const std::vector<cache::DeepseekV4CompressState *> &states, const Tensor &table) const {
    const auto config = infini::ops::KvCompressInfinilm::DefaultConfig(runtime.device().type());
    size_t rows = 0;
    for (size_t i = 0; i < projected.size(); ++i) {
        rows += (starts[i] + projected[i]->size(0)) / ratio_ - starts[i] / ratio_;
    }
    auto pooled = Tensor::empty(runtime, {rows, dim_}, indexer_ ? DataType::kFloat32 : DataType::kBFloat16);
    auto positions = Tensor::empty(runtime, {rows}, DataType::kInt64);
    std::vector<Tensor> kv_rows, score_rows, kv_states, score_states, pooled_rows, position_rows;
    std::vector<int64_t> pool_starts;
    size_t offset = 0;
    for (size_t i = 0; i < projected.size(); ++i) {
        const auto start = starts[i], tokens = projected[i]->size(0);
        const auto count = (start + tokens) / ratio_ - start / ratio_;
        auto values = pooled->narrow({{0, offset, count}});
        auto group_positions = positions->narrow({{0, offset, count}});
        offset += count;
        const auto width = projected[i]->size(1) / 2;
        auto kv = projected[i]->narrow({{1, 0, width}}), score = projected[i]->narrow({{1, width, width}});
        auto &state = *states[i];
        if (state.checkpointed) {
            state.ape = ape_;
            state.checkpoint_inputs.emplace_back(kv, score);
        }
        kv_rows.push_back(kv);
        score_rows.push_back(score);
        pool_starts.push_back(start);
        kv_states.push_back(state.kv);
        score_states.push_back(state.score);
        pooled_rows.push_back(values);
        position_rows.push_back(group_positions);
    }
    if (!kv_rows.empty()) {
        execution::submit<infini::ops::KvCompressInfinilm>(runtime, config, kv_rows, score_rows, ape_, pool_starts,
                                                           kv_states, score_states, pooled_rows, position_rows);
    }
    if (!rows) {
        return pooled;
    }
    auto out = norm(runtime, pooled, indexer_ ? norm_fp32_ : norm_, eps_);
    rope(runtime, out, positions, table);
    return indexer_ ? cast(runtime, out, DataType::kBFloat16) : out;
}
DeepseekV4Compressor::PreparedOutput DeepseekV4Compressor::forward_prepared(Runtime &runtime,
                                                                            const Tensor &projected, const Tensor &starts, const Tensor &slots,
                                                                            const Tensor &kv_state, const Tensor &score_state, size_t cache_stride, const Tensor &table) const {
    const auto batch = starts->numel(), tokens = projected->size(0) / batch;
    const auto width = projected->size(1) / 2, maximum = (tokens + ratio_ - 1) / ratio_;
    auto kv = projected->narrow({{1, 0, width}})->view({batch, tokens, width});
    auto scores = projected->narrow({{1, width, width}})->view({batch, tokens, width});
    auto pooled = Tensor::empty(runtime, {batch, maximum, dim_}, indexer_ ? DataType::kFloat32 : DataType::kBFloat16);
    auto positions = Tensor::empty(runtime, {batch, maximum}, DataType::kInt64);
    auto write_slots = Tensor::empty(runtime, {batch, maximum}, DataType::kInt64);
    auto counts = Tensor::empty(runtime, {batch}, DataType::kInt32);
    execution::submit<infini::ops::KvCompressInfinilm>(runtime, infini::ops::KvCompressInfinilm::DefaultConfig(runtime.device().type()),
                                                       kv, scores, ape_, starts, slots, static_cast<int64_t>(cache_stride), kv_state, score_state,
                                                       pooled, positions, write_slots, counts);
    using Op = infini::ops::RmsNormRotaryInfinilm;
    auto values = Tensor::empty(runtime, {batch * maximum, dim_}, DataType::kBFloat16);
    execution::submit<Op>(runtime, Op::DefaultConfig(runtime.device().type()), pooled->view({batch * maximum, dim_}),
                          indexer_ ? norm_fp32_ : norm_, positions, table, static_cast<float>(eps_), values);
    return {values, write_slots->view({batch * maximum})};
}
} // namespace infinilm::models::deepseek_v4
#endif
