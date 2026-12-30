#pragma once

#include "../../engine/window_workspace.hpp"
#include "attention_ops.hpp"
#include "global_cache.hpp"
#include "index_selection.hpp"
#include "sparse_prefill.hpp"
#include <base/paged_index_scores.h>
#include <base/sparse_gather_map.h>

namespace infinilm::v2::deepseek_v41 {

// Rank-local inputs for a single compression ratio. Page tables are per
// request, not repeated per query. Lengths include only causally visible rows.
struct PageView {
    runtime::Tensor pages, requests, lengths;
    int64_t page_size;
};

// Reuse one score slab and a gathered tail across query tiles and layers.
// Only selected IDs and the publisher's candidate list persist across layers.
class PagedAttention {
    using Tensor = runtime::Tensor;
    StatePlan plan_;
    IndexSelection selection_;
    size_t rows_, tile_, context_, k_;
    int64_t block_;
    Tensor scores_, physical_, joint_;
    int selected_by_{-1};
    bool published_{false};
    const SparsePrefill *provider_{nullptr};
    size_t live_context_{0};

public:
    PagedAttention(runtime::Runtime &rt, const StatePlan &plan, const nlohmann::json &text,
                   size_t rows, size_t tile, size_t max_context, const Tensor &scores = {})
        : plan_(plan), selection_(rt, plan, text, rows), rows_(rows), tile_(std::min(tile, rows)),
          context_(max_context), k_(selection_.positions()->size(1)), block_(text.at("candidate_block_size").get<int>()) {
        if (!tile_ || !context_ || context_ > INT32_MAX || tile_ > INT32_MAX / k_ || k_ > INT32_MAX - plan.window) {
            throw std::invalid_argument("invalid paged attention bucket");
        }
        if (scores && (scores->numel() < tile_ * context_ || scores->dtype() != runtime::DataType::kFloat32 || scores->ndim() != 1)) {
            throw std::invalid_argument("invalid shared DeepSeek score workspace");
        }
        scores_ = scores ? scores : Tensor::empty(rt, {tile_ * context_}, runtime::DataType::kFloat32);
        physical_ = Tensor::empty(rt, {tile_ * k_}, runtime::DataType::kInt32);
        joint_ = Tensor::empty(rt, {tile_, 1, k_ + plan.window}, runtime::DataType::kInt32);
    }

    size_t extra_rows() const { return tile_ * k_; }
    void bind_prefill(const SparsePrefill *provider, size_t max_end) {
        provider_ = provider;
        live_context_ = max_end;
    }
    const SparsePrefill *provider() const { return provider_; }
    const Tensor &positions() const { return selection_.positions(); }
    const Tensor &candidates() const { return selection_.candidates(); }
    void begin_batch() {
        selected_by_ = -1;
        published_ = false;
    }

    // index_query is already RoPE-rotated and FP4-rounded. Weights include
    // the head scale. Both can be absent on layers reusing prior selection.
    void forward(runtime::Runtime &rt, int layer, const GlobalCache &cache,
                 const PageView &view, const WindowWorkspace &window,
                 const Tensor &index_query, const Tensor &weights,
                 const Tensor &query, const Tensor &sink, Tensor &out) {
        auto spec = plan_.layers.at(layer);
        if (!spec.ratio || view.page_size <= 0 || view.page_size > INT32_MAX || query->ndim() != 3 || query->size(0) != rows_ || view.lengths->numel() != rows_ || view.requests->numel() != rows_ || window.indices()->size(0) != rows_ || window.indices()->size(2) != size_t(plan_.window) || window.bank()->size(2) != query->size(2) || out->shape() != query->shape() || window.bank()->size(0) - window.local_rows() < extra_rows()) {
            throw std::invalid_argument("inconsistent compressed attention inputs");
        }
        bool score = spec.index_source == layer;
        if (score && (!index_query || !weights)) {
            throw std::invalid_argument("missing index query or weights");
        }
        if (!score && selected_by_ != spec.index_source) {
            throw std::logic_error("missing index selection from source layer");
        }
        const auto &keys = cache.packed_keys(layer);
        const auto limit = (context_ + spec.ratio - 1) / spec.ratio;
        const auto candidate_width = selection_.candidates() ? selection_.candidates()->size(1) * block_ : 0;
        // Eager prefill knows a safe upper bound for every row. Graphs must
        // retain their bucket bound, independent of the capture input.
        const size_t live = (live_context_ + spec.ratio - 1) / spec.ratio;
        const size_t span = provider_ && live ? live : limit;
        const bool consumer = plan_.candidate_source >= 0 && layer > plan_.candidate_source;
        const bool compact = consumer && span > candidate_width;
        if (compact && !published_) {
            throw std::logic_error("missing candidate blocks");
        }
        size_t width = consumer ? std::min(limit, candidate_width) : limit;
        // Even compact LightOp scores use request-major scratch. Account for
        // the full live key span, not just the compact output stride.
        size_t aligned = ((live + 3) / 4) * 4;
        const bool vendor_scores = provider_ && aligned && aligned <= limit && view.pages->size(0) <= 65535 && aligned * view.pages->size(0) <= (1u << 22) && (compact ? provider_->supports_candidates() : aligned <= width);
        if (vendor_scores && !compact) {
            width = aligned;
        } else if (!compact && live) {
            // Native decode also uses a bounded dense range. Keep a small
            // number of shapes, not a descriptor per generated position.
            size_t bucket = 1;
            while (bucket < live) {
                bucket *= 2;
            }
            width = std::min(width, bucket);
        }
        for (size_t offset = 0; offset < rows_; offset += tile_) {
            size_t n = std::min(tile_, rows_ - offset);
            auto slice = [&](const Tensor &x) { return x->narrow({{0, offset, n}}); };
            auto lengths = slice(view.lengths), requests = slice(view.requests);
            if (score) {
                auto slab = scores_->narrow({{0, 0, n * width}})->view({n, width});
                if (vendor_scores) {
                    provider_->score(rt, slice(index_query), slice(weights), keys, view.pages, requests, lengths, view.page_size,
                                     slab, aligned, compact ? slice(selection_.candidates()) : Tensor{});
                } else {
                    auto blocks = compact ? std::make_optional(slice(selection_.candidates())) : std::nullopt;
                    using Score = infini::ops::PagedIndexScores;
                    execution::submit<Score>(rt, execution::RecordingPolicy::DeviceOnly, Score::DefaultConfig(rt.device().type()),
                                             slice(index_query), slice(weights), keys, view.pages, requests, lengths, blocks, view.page_size, block_, slab);
                }
                selection_.select(rt, layer, slab, lengths, compact, offset);
            }
            auto physical = physical_->narrow({{0, 0, n * k_}});
            auto joint = joint_->narrow({{0, 0, n}});
            using Map = infini::ops::SparseGatherMap;
            execution::submit<Map>(rt, execution::RecordingPolicy::DeviceOnly, Map::DefaultConfig(rt.device().type()),
                                   slice(window.indices()), slice(selection_.positions()), view.pages, requests, lengths, view.page_size,
                                   int64_t(keys->size(0)), int64_t(window.local_rows()), physical, joint);
            auto y = slice(out);
            if (provider_) {
                provider_->attend(rt, slice(query), window.bank(), joint, sink, y, window.local_rows(), physical, cache.packed_kv(layer));
            } else {
                auto packed = window.bank()->narrow({{0, window.local_rows(), n * k_}})->view({n * k_, query->size(2)});
                cache.gather_kv(rt, layer, physical, packed);
                sparse_attention(rt, slice(query), window.bank(), joint, sink, y);
            }
        }
        selected_by_ = spec.index_source;
        if (layer == plan_.candidate_source) {
            published_ = true;
        }
    }
};
} // namespace infinilm::v2::deepseek_v41
