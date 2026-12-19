#if defined(INFINILM_V4_BLOCK_FP8)
#include "deepseek_v4_cache.hpp"
#include "../execution/submit.hpp"

#include <algorithm>
#include <numeric>

namespace infinilm::cache {
void DeepseekV4Cache::prepare_save(runtime::Runtime &runtime) {
    saved_position_ = next_position;
    saved_mtp_position_ = mtp_next_position;
    if (!pool_state_ || !pool_snapshots_.empty()) {
        return;
    }
    // Pool layout and backing storage are fixed for the lifetime of this row.
    auto saved = runtime::Tensor::empty(runtime, pool_state_->shape(), pool_state_->dtype());
    pool_snapshots_.resize(layers.size());
    size_t offset = 0;
    for (size_t i = 0; i < layers.size(); ++i) {
        const auto start = offset;
        for (auto *pool : {&layers[i].compressor, &layers[i].index_compressor}) {
            if (!pool->kv) {
                continue;
            }
            const auto elements = pool->kv->numel();
            pool->saved_kv = saved->narrow({{0, offset, elements}})->view(pool->kv->shape());
            pool->saved_score = saved->narrow({{0, offset + elements, elements}})->view(pool->score->shape());
            offset += 2 * elements;
        }
        if (offset > start) {
            pool_snapshots_[i] = {pool_state_->narrow({{0, start, offset - start}}), saved->narrow({{0, start, offset - start}})};
        }
    }
}

void DeepseekV4Cache::save_overlap(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states) {
    std::vector<runtime::Tensor> live, saved;
    for (auto *state : states) {
        // At offset 3 the anchor itself completes the group. A rejected
        // second token only writes a future slot, also true for ratio 128.
        if (state->next_position % 4 != 2) {
            continue;
        }
        state->prepare_save(runtime);
        for (size_t i = 0; i < state->layers.size(); ++i) {
            if (state->storage->ratios[i] == 4) {
                const auto &[src, dst] = state->pool_snapshots_[i];
                live.push_back(src);
                saved.push_back(dst);
            }
        }
    }
    if (!live.empty()) {
        execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(runtime.device().type()), live, saved);
    }
}

void DeepseekV4Cache::restore_overlap(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states,
                                      const int64_t *accepted, size_t stride) {
    std::vector<runtime::Tensor> saved, live;
    for (size_t i = 0; i < states.size(); ++i) {
        auto *state = states[i];
        if (state->next_position % 4 != 2 || accepted[i * stride] == 2) {
            continue;
        }
        // Roll back the four history rows shifted by the rejected draft.
        // Keep the current group including its anchor at offset 2. The next
        // input replaces offset 3 before pooling, just as for partial groups.
        for (size_t l = 0; l < state->layers.size(); ++l) {
            if (state->storage->ratios[l] != 4) {
                continue;
            }
            auto &layer = state->layers[l];
            for (const auto *pool : {&layer.compressor, &layer.index_compressor}) {
                if (pool->kv) {
                    saved.push_back(pool->saved_kv->narrow({{0, 0, 4}}));
                    saved.push_back(pool->saved_score->narrow({{0, 0, 4}}));
                    live.push_back(pool->kv->narrow({{0, 0, 4}}));
                    live.push_back(pool->score->narrow({{0, 0, 4}}));
                }
            }
        }
    }
    if (!saved.empty()) {
        execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(runtime.device().type()), saved, live);
    }
}

void DeepseekV4Cache::save(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states, size_t verify_tokens) {
    // Both raw rings hold 256 slots. At most 127 history tokens and 128
    // verification tokens coexist. Causal reads cannot see a rejected suffix
    // before the next write replaces it, so only the compressor needs a snapshot.
    std::vector<runtime::Tensor> live, saved;
    for (auto *state : states) {
        state->prepare_save(runtime);
        for (size_t i = 0; i < state->layers.size(); ++i) {
            const auto ratio = state->storage->ratios[i];
            if (!ratio) {
                continue;
            }
            auto &layer = state->layers[i];
            // Non-overlapping groups consume future slots only when the group
            // completes. Within one group, rejected slots are overwritten first.
            const bool crossing = state->next_position / ratio != (state->next_position + verify_tokens - 1) / ratio;
            // Overlapping groups shift their history on completion. An
            // incomplete group writes only future slots, which a subsequent
            // call overwrites before reading them, even on a zero-token commit.
            const bool shift = ratio == 4 && state->next_position % ratio + verify_tokens >= ratio;
            layer.compressor.checkpointed = shift || crossing;
            layer.index_compressor.checkpointed = shift;
            if (layer.compressor.checkpointed) {
                const auto &[source, target] = state->pool_snapshots_[i];
                live.push_back(source);
                saved.push_back(target);
            }
        }
    }
    if (!live.empty()) {
        execution::submit<infini::ops::CopyBatch>(runtime, infini::ops::CopyBatch::DefaultConfig(runtime.device().type()), live, saved);
    }
}

void DeepseekV4Cache::restore(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states,
                              const runtime::Tensor &accepted) {
    std::vector<int64_t> pool_starts;
    std::vector<runtime::Tensor> saved_kv, saved_scores, kv, scores, ape, pool_counts, kv_states, score_states;
    for (size_t i = 0; i < states.size(); ++i) {
        auto *state = states[i];
        const auto count = accepted->narrow({{0, i, 1}, {1, 0, 1}})->view({});
        for (auto &layer : state->layers) {
            for (auto *pool : {&layer.compressor, &layer.index_compressor}) {
                if (!pool->checkpointed) {
                    continue;
                }
                pool->checkpointed = false;
                saved_kv.push_back(pool->saved_kv);
                saved_scores.push_back(pool->saved_score);
                // Verification stays within one decoder chunk.
                kv.push_back(pool->checkpoint_inputs.front().first);
                scores.push_back(pool->checkpoint_inputs.front().second);
                ape.push_back(pool->ape);
                pool_starts.push_back(state->saved_position_);
                pool_counts.push_back(count);
                kv_states.push_back(pool->kv);
                score_states.push_back(pool->score);
                pool->checkpoint_inputs.clear();
            }
        }
        state->next_position = state->saved_position_;
        state->mtp_next_position = state->saved_mtp_position_;
    }
    if (!kv.empty()) {
        execution::submit<infini::ops::KvCompressCommitInfinilm>(runtime, infini::ops::KvCompressCommitInfinilm::DefaultConfig(runtime.device().type()),
                                                                 saved_kv, saved_scores, kv, scores, ape, pool_counts, pool_starts, kv_states, score_states);
    }
}

DeepseekV4CacheStorage::DeepseekV4CacheStorage(runtime::Runtime &runtime, const config::ModelConfig &config,
                                               size_t length, size_t count)
    : capacity(length), rows(count), window(config.get<size_t>("sliding_window")),
      raw_capacity((window + DeepseekV4LayerState::raw_page_size - 1) / DeepseekV4LayerState::raw_page_size * DeepseekV4LayerState::raw_page_size),
      ratios(config.get<std::vector<size_t>>("compress_ratios")), free_slots(count) {
    using runtime::DataType;
    using runtime::Tensor;
    std::iota(free_slots.rbegin(), free_slots.rend(), 0);
    std::vector<int64_t> host_positions(capacity);
    std::iota(host_positions.begin(), host_positions.end(), 0);
    positions = Tensor::empty(runtime, {capacity}, DataType::kInt64);
    positions->copy_from(runtime, Tensor::from_blob(host_positions.data(), {capacity}, DataType::kInt64,
                                                    {runtime::Device::Type::kCpu, 0}));
    for (auto &position : host_positions) {
        position %= raw_capacity;
    }
    ring_slots = Tensor::empty(runtime, {capacity}, DataType::kInt64);
    ring_slots->copy_from(runtime, Tensor::from_blob(host_positions.data(), {capacity}, DataType::kInt64,
                                                     {runtime::Device::Type::kCpu, 0}));
    if (std::find(ratios.begin(), ratios.end(), 4) != ratios.end()) {
        std::vector<int32_t> row_ends(capacity);
        for (size_t i = 0; i < capacity; ++i) {
            row_ends[i] = static_cast<int32_t>((i + 1) / 4);
        }
        index_row_ends = Tensor::empty(runtime, {capacity}, DataType::kInt32);
        index_row_ends->copy_from(runtime, Tensor::from_blob(row_ends.data(), {capacity}, DataType::kInt32,
                                                             {runtime::Device::Type::kCpu, 0}));
    }
    const auto allocate_pages = [&](size_t tokens, size_t page_size) {
        const auto stride = (page_size * 584 + 575) / 576 * 576;
        return Tensor::empty(runtime, {rows * ((tokens + page_size - 1) / page_size), stride}, DataType::kUInt8);
    };
    size_t pool_elements = 0;
    for (size_t i = 0; i < config.get<size_t>("num_hidden_layers"); ++i) {
        DeepseekV4LayerPages pages;
        pages.raw = allocate_pages(window, DeepseekV4LayerState::raw_page_size);
        if (ratios[i]) {
            pages.compressed_page_size = ratios[i] == 4 ? 64 : 2;
            pages.compressed = allocate_pages(capacity / ratios[i], pages.compressed_page_size);
        }
        if (ratios[i] == 4) {
            pages.index_keys = Tensor::empty(runtime, {rows * (capacity / 4), 128}, DataType::kUInt8);
            pages.index_scales = Tensor::empty(runtime, {rows * (capacity / 4)}, DataType::kFloat32);
        }
        pool_elements += ratios[i] == 4 ? 2 * (8 * 1024 + 8 * 256) : ratios[i] ? 2 * 128 * 512
                                                                               : 0;
        layers.push_back(std::move(pages));
    }
    if (pool_elements) {
        pool = Tensor::empty(runtime, {rows, pool_elements}, DataType::kFloat32);
        size_t offset = 0;
        const auto bind = [&](size_t count, size_t width) {
            auto view = pool->narrow({{1, offset, count * width}})->as_strided({rows, count, width}, {static_cast<runtime::Stride>(pool_elements), static_cast<runtime::Stride>(width), 1});
            offset += count * width;
            return view;
        };
        for (size_t i = 0; i < layers.size(); ++i) {
            if (!ratios[i]) {
                continue;
            }
            const size_t count = ratios[i] == 4 ? 8 : 128, width = ratios[i] == 4 ? 1024 : 512;
            layers[i].pool_kv = bind(count, width);
            layers[i].pool_score = bind(count, width);
            if (ratios[i] == 4) {
                layers[i].index_pool_kv = bind(8, 256);
                layers[i].index_pool_score = bind(8, 256);
            }
        }
    }
    if (config.get_or<bool>("enable_mtp", false)) {
        mtp.raw = allocate_pages(window, DeepseekV4LayerState::raw_page_size);
    }
}

DeepseekV4Cache::DeepseekV4Cache(std::shared_ptr<DeepseekV4CacheStorage> shared)
    : storage(std::move(shared)), slot(storage->free_slots.back()), capacity(storage->capacity) {
    positions = storage->positions;
    const auto bind_pages = [&](const DeepseekV4LayerPages &pages) {
        DeepseekV4LayerState state;
        state.ring_slots = storage->ring_slots;
        state.raw_pages = pages.raw;
        const auto raw_count = pages.raw->size(0) / storage->rows;
        state.raw_page_offset = slot * raw_count;
        state.raw_kv = pages.raw->narrow({{0, state.raw_page_offset, raw_count}});
        state.compressed_page_size = pages.compressed_page_size;
        if (pages.compressed) {
            state.compressed_pages = pages.compressed;
            const auto count = pages.compressed->size(0) / storage->rows;
            state.compressed_page_offset = slot * count;
            state.compressed_kv = pages.compressed->narrow({{0, state.compressed_page_offset, count}});
        }
        return state;
    };
    if (storage->pool) {
        pool_state_ = storage->pool->narrow({{0, slot, 1}})->view({storage->pool->size(1)});
    }
    size_t pool_offset = 0;
    const auto bind_pool = [&](size_t rows, size_t width) {
        auto view = pool_state_->narrow({{0, pool_offset, rows * width}})->view({rows, width});
        pool_offset += rows * width;
        return view;
    };
    for (size_t i = 0; i < storage->layers.size(); ++i) {
        auto state = bind_pages(storage->layers[i]);
        const auto ratio = storage->ratios[i];
        if (ratio) {
            const size_t rows = ratio == 4 ? 8 : 128, width = ratio == 4 ? 1024 : 512;
            state.compressor.kv = bind_pool(rows, width);
            state.compressor.score = bind_pool(rows, width);
        }
        if (ratio == 4) {
            state.index_keys = storage->layers[i].index_keys->narrow({{0, slot * (capacity / 4), capacity / 4}});
            state.index_scales = storage->layers[i].index_scales->narrow({{0, slot * (capacity / 4), capacity / 4}});
            state.index_row_ends = storage->index_row_ends;
            state.index_compressor.kv = bind_pool(8, 256);
            state.index_compressor.score = bind_pool(8, 256);
        }
        layers.push_back(std::move(state));
    }
    if (storage->mtp.raw) {
        mtp = bind_pages(storage->mtp);
    }
    storage->free_slots.pop_back();
}

DeepseekV4Cache::~DeepseekV4Cache() {
    storage->free_slots.push_back(slot);
}

} // namespace infinilm::cache
#endif
