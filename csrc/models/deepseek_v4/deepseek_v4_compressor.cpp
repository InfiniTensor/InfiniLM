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
bool DeepseekV4Compressor::store_decode(Runtime &runtime, const Tensor &projected,
                                        const Tensor &starts, const Tensor &slots,
                                        const cache::DeepseekV4LayerPages &pages, size_t cache_stride,
                                        const Tensor &table, const DeepseekV4Compressor *indexer,
                                        const Tensor &index, size_t index_capacity,
                                        const std::vector<Tensor> &queries, const std::vector<Tensor> &outputs) const {
#if defined(INFINI_OPS_BASE_POOL_STORE_INFINILM_H_)
    const auto type = runtime.device().type();
    if (type != runtime::Device::Type::kMoore || indexer_ || dim_ != 512 || table->size(1) != 64
        || !table->is_contiguous() || projected->size(0) > 2 * starts->numel()) {
        return false;
    }
    using Store = infini::ops::PoolStoreInfinilm;
    const auto stride = static_cast<int64_t>(cache_stride);
    const auto page_size = static_cast<int64_t>(pages.compressed_page_size);
    if (ratio_ == 128 && !indexer && queries.empty()) {
        execution::submit<Store>(runtime, Store::DefaultConfig(type), projected, ape_, norm_, starts, slots, table,
                                 static_cast<float>(eps_), stride, page_size, pages.pool_kv, pages.pool_score, pages.compressed);
        return true;
    }
    if (ratio_ == 4 && indexer && indexer->indexer_ && indexer->dim_ == 128 && indexer->ratio_ == 4
        && indexer->eps_ == eps_ && indexer->norm_fp32_ && index_capacity && index_capacity <= table->size(0) / 4) {
        if (!queries.empty()) {
#if defined(INFINI_OPS_MOORE_POOL_QUERY)
            execution::submit<Store>(runtime, Store::DefaultConfig(type), projected, ape_, norm_, starts, slots, table,
                                     static_cast<float>(eps_), stride, page_size, pages.pool_kv, pages.pool_score, pages.compressed,
                                     index, indexer->ape_, indexer->norm_fp32_, static_cast<int64_t>(index_capacity),
                                     pages.index_pool_kv, pages.index_pool_score, pages.index_keys, pages.index_scales, queries, outputs);
            return true;
#else
            return false;
#endif
        }
        execution::submit<Store>(runtime, Store::DefaultConfig(type), projected, ape_, norm_, starts, slots, table,
                                 static_cast<float>(eps_), stride, page_size, pages.pool_kv, pages.pool_score, pages.compressed,
                                 index, indexer->ape_, indexer->norm_fp32_, static_cast<int64_t>(index_capacity),
                                 pages.index_pool_kv, pages.index_pool_score, pages.index_keys, pages.index_scales);
        return true;
    }
#endif
    return false;
}

void DeepseekV4Compressor::store_prepared(Runtime &runtime, const Tensor &projected,
                                          const Tensor &starts, const Tensor &slots,
                                          const cache::DeepseekV4LayerPages &pages, size_t cache_stride,
                                          const Tensor &table) const {
    const auto &kv_state = indexer_ ? pages.index_pool_kv : pages.pool_kv;
    const auto &score_state = indexer_ ? pages.index_pool_score : pages.pool_score;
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
    const auto type = runtime.device().type();
    auto rows = pooled->view({batch * maximum, dim_});
    auto indices = write_slots->view({batch * maximum});
    const auto &weight = indexer_ ? norm_fp32_ : norm_;
    const auto page_size = static_cast<int64_t>(pages.compressed_page_size);
#if defined(INFINI_OPS_BASE_ROTARY_CACHE_STORE_INFINILM_H_)
    if (type == runtime::Device::Type::kMoore && table->size(1) == 64 && table->is_contiguous()
        && ((indexer_ && dim_ == 128) || (!indexer_ && dim_ == 512))) {
        using Store = infini::ops::RotaryCacheStoreInfinilm;
        if (indexer_) {
            execution::submit<Store>(runtime, Store::DefaultConfig(type), rows, weight, positions, table,
                                     indices, static_cast<float>(eps_), pages.index_keys, pages.index_scales);
        } else {
            execution::submit<Store>(runtime, Store::DefaultConfig(type), rows, weight, positions, table,
                                     indices, static_cast<float>(eps_), page_size, pages.compressed);
        }
        return;
    }
#endif
    using Op = infini::ops::RmsNormRotaryInfinilm;
    auto values = Tensor::empty(runtime, rows->shape(), DataType::kBFloat16);
    execution::submit<Op>(runtime, Op::DefaultConfig(type), rows, weight, positions, table, static_cast<float>(eps_), values);
    if (indexer_) {
        auto bytes = Tensor::empty(runtime, values->shape(), DataType::kUInt8);
        auto scales = Tensor::empty(runtime, {values->size(0), 1}, DataType::kFloat32);
        execution::submit<infini::ops::BlockQuant>(runtime, infini::ops::BlockQuant::DefaultConfig(type),
                                                   values, int64_t{128}, bytes, scales);
        execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(type),
                                                  std::vector<Tensor>{bytes, scales}, indices,
                                                  std::vector<Tensor>{pages.index_keys, pages.index_scales->view({pages.index_scales->numel(), 1})});
    } else {
        using CacheStore = infini::ops::MlaCacheStoreInfinilm;
        execution::submit<CacheStore>(runtime, CacheStore::DefaultConfig(type), values, indices, page_size, pages.compressed);
    }
}
} // namespace infinilm::models::deepseek_v4
#endif
