#pragma once
#include "../../engine/execution_ticket.hpp"
#include "decoder_cache.hpp"

namespace infinilm::v2::deepseek_v41 {

// Per graph bucket. Keep the page tables, lengths and write destinations
// at fixed addresses; never capture the first request's physical page IDs.
class DecoderStep {
    using T = runtime::Tensor;
    using D = runtime::DataType;
    DecoderCache &cache_;
    const WindowLayout layout_;
    const size_t limit_;
    ScheduledState meta_;
    AttentionBatch inputs_;
    T local_rope_, compressed_rope_, table_, positions_;
    RankTicket upload_;
    int32_t *staging() {
        return reinterpret_cast<int32_t *>(upload_.host->data() + positions_->nbytes());
    }
    size_t full_cols_, pair_cols_;

    void stage_table(const ScheduleBatch &batch, bool pairs, size_t width) {
        for (size_t i = 0; i < batch.requests.size(); ++i) {
            const auto &r = *batch.requests[i];
            const auto &map = pairs ? r.state_tables.at(StatePlan::pair_group) : r.block_table;
            auto n = pairs ? batch.ends[i] / 2 : batch.ends[i];
            auto page = pairs ? cache_.pair_page : cache_.page;
            std::copy_n(map.begin(), (n + page - 1) / page, staging() + (pairs ? 0 : layout_.groups * pair_cols_) + i * width);
        }
    }

public:
    DecoderBucket bucket;
    DecoderStep(const DecoderStep &) = delete;
    DecoderStep &operator=(const DecoderStep &) = delete;
    DecoderStep(runtime::Runtime &rt, const nlohmann::json &c, const ::infinilm::engine::distributed::RankInfo &rank,
                DecoderCache &cache, WindowLayout layout, size_t tile, size_t max_context,
                T local_rope, T compressed_rope)
        : cache_(cache), layout_(layout), limit_(max_context), local_rope_(local_rope), compressed_rope_(compressed_rope),
          full_cols_((limit_ + cache.page - 1) / cache.page), pair_cols_((limit_ / 2 + cache.pair_page - 1) / cache.pair_page),
          bucket(rt, c, rank, layout, tile, limit_, cache.score_workspace) {
        if (layout.capacity != int(cache.capacity) || layout.slots != int(cache.slots())) {
            throw std::invalid_argument("DeepSeek bucket and cache dimensions differ");
        }
        for (const auto &layer : cache.layers) {
            const auto &rope = cache.plan.layers.at(layer.index).ratio ? compressed_rope_ : local_rope_;
            if (!rope || rope->size(0) < limit_) {
                throw std::invalid_argument("missing rotary positions");
            }
        }
        const size_t rows = layout.rows, groups = layout.groups;
        pair_cols_ = std::max<size_t>(1, pair_cols_);
        auto &desc = bucket.attention.window.descriptors();
        const size_t entries = groups * (full_cols_ + pair_cols_) + 5 * rows;
        upload_.upload_bytes = 2 * rows * sizeof(int64_t) + entries * sizeof(int32_t) + desc->nbytes();
        upload_.gpu = rt.allocateMemory(upload_.upload_bytes);
        upload_.host = rt.allocatePinnedHostMemory(upload_.upload_bytes);
        auto *base = upload_.gpu->data();
        positions_ = T::from_blob(base, {2 * rows}, D::kInt64, rt.device(), upload_.gpu);
        table_ = T::from_blob(base + positions_->nbytes(), {entries}, D::kInt32, rt.device(), upload_.gpu);
        desc = T::from_blob(base + positions_->nbytes() + table_->nbytes(), {groups, 5}, D::kInt32, rt.device(), upload_.gpu);
        auto slice = [&](size_t begin, size_t len) { return table_->narrow({{0, begin, len}}); };
        const size_t start = groups * (full_cols_ + pair_cols_);
        auto requests = slice(start, rows);
        inputs_.positions = positions_->narrow({{0, 0, rows}});
        inputs_.full = {{slice(groups * pair_cols_, groups * full_cols_)->view({groups, full_cols_}), requests,
                         slice(start + rows, rows), int64_t(cache.page)},
                        slice(start + 2 * rows, rows),
                        inputs_.positions};
        inputs_.pairs = {{slice(0, groups * pair_cols_)->view({groups, pair_cols_}), requests,
                          slice(start + 3 * rows, rows), int64_t(cache.pair_page)},
                         slice(start + 4 * rows, rows),
                         positions_->narrow({{0, rows, rows}})};
    }

    // Only the previous DMA must retire before reusing pinned storage.
    // Neither the host batch nor the graph owns mutable request tables.
    void stage(runtime::Runtime &rt, const ScheduleBatch &batch) {
        if (batch.ends.size() != batch.requests.size() || batch.empty()) {
            throw std::invalid_argument("invalid DeepSeek step");
        }
        for (size_t i = 0; i < batch.ends.size(); ++i) {
            if (batch.ends[i] > limit_) {
                throw std::out_of_range("DeepSeek context exceeds bucket");
            }
            cache_.validate(*batch.requests[i], batch.ends[i]);
        }
        meta_.prepare(batch, layout_, cache_.page, cache_.pair_page);
        upload_.wait();
        upload_.prepare_event(rt);
        std::fill_n(staging(), table_->numel(), -1);
        stage_table(batch, true, pair_cols_);
        stage_table(batch, false, full_cols_);
        auto it = staging() + layout_.groups * (pair_cols_ + full_cols_);
        for (const auto *v : {&meta_.requests, &meta_.full_lengths, &meta_.full_writes, &meta_.pair_lengths, &meta_.pair_writes}) {
            it = std::copy(v->begin(), v->end(), it);
        }
        auto *rope = reinterpret_cast<int64_t *>(upload_.host->data());
        auto second = std::copy(meta_.full_rope.begin(), meta_.full_rope.end(), rope);
        std::copy(meta_.pair_rope.begin(), meta_.pair_rope.end(), second);
        std::memcpy(it, meta_.windows.data(), meta_.windows.size() * sizeof(WindowRun));
        rt.memcpyH2D(upload_.gpu->data(), upload_.host->data(), upload_.upload_bytes, true);
        upload_.record(rt);
    }

    // Model weights, history, ring and cache are shared across all buckets.
    // The observer is optional and is only used by differential tests.
    template <class Observer>
    void forward(runtime::Runtime &rt, const T &tokens, DecoderState &state, Observer observe) {
        if (cache_.engram) {
            bucket.begin_batch(rt, tokens, *cache_.engram);
        } else {
            bucket.begin_batch(rt);
        }
        for (auto &layer : cache_.layers) {
            inputs_.rope = cache_.plan.layers[layer.index].ratio ? compressed_rope_ : local_rope_;
            bucket.forward(rt, layer, cache_.global, inputs_, state, state);
            observe(layer, bucket, state);
        }
    }
    void forward(runtime::Runtime &rt, const T &tokens, DecoderState &state) {
        forward(rt, tokens, state, [](auto &, auto &, auto &) {});
    }
    void submitted(const ScheduleBatch &batch) {
        for (size_t i = 0; i < batch.requests.size(); ++i) {
            cache_.submitted(*batch.requests[i], batch.ends[i]);
        }
    }
};
} // namespace infinilm::v2::deepseek_v41
