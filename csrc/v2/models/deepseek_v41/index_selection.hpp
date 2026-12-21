#pragma once
#include "execution/submit.hpp"
#include "state_plan.hpp"
#include <base/ragged_block_topk.h>

namespace infinilm::v2::deepseek_v41 {

// One graph-stable selection per query tile. Forward layers in order: a
// publisher emits a coarse list AND its own token choices. Later indexers
// score the compact list, while layers without an indexer reuse positions().
class IndexSelection {
public:
    IndexSelection(runtime::Runtime &rt, const StatePlan &plan, const nlohmann::json &text, size_t rows)
        : plan_(plan), block_(text.at("candidate_block_size").get<int>()) {
        int k = text.at("index_topk").get<int>();
        int blocks = text.at("candidate_topk_blocks").get<int>();
        if (!rows || rows > INT32_MAX || block_ <= 0 || k <= 0 || blocks <= 0 || blocks > INT32_MAX / block_) {
            throw std::invalid_argument("invalid DeepSeek index selection shape");
        }
        positions_ = runtime::Tensor::empty(rt, {rows, size_t(k)}, runtime::DataType::kInt32);
        if (plan.candidate_source >= 0) {
            candidates_ = runtime::Tensor::empty(rt, {rows, size_t(blocks)}, runtime::DataType::kInt32);
        }
    }
    // A model may skip compaction when all reachable blocks fit; that
    // decision must use the bucket upper bound, not host reads of lengths.
    void select(runtime::Runtime &rt, int layer, const runtime::Tensor &scores,
                const runtime::Tensor &lengths, bool compact, size_t offset = 0) {
        if (layer < 0 || plan_.layers.at(layer).index_source != layer || scores->ndim() != 2) {
            throw std::invalid_argument("layer does not own an indexer");
        }
        if (compact && (plan_.candidate_source < 0 || layer <= plan_.candidate_source || scores->ndim() != 2 || scores->size(1) != candidates_->size(1) * block_)) {
            throw std::invalid_argument("invalid compact index scores");
        }
        if (!compact && plan_.candidate_source >= 0 && layer > plan_.candidate_source && scores->size(1) > candidates_->size(1) * block_) {
            throw std::invalid_argument("consumer scores must be restricted to published candidates");
        }
        using Op = infini::ops::RaggedBlockTopk;
        auto submit = [&](const std::optional<runtime::Tensor> &blocks, bool publish, runtime::Tensor &output) {
            execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                                  scores, lengths, blocks, block_, publish, output);
        };
        auto n = scores->size(0);
        auto positions = positions_->narrow({{0, offset, n}});
        if (layer == plan_.candidate_source) {
            auto blocks = candidates_->narrow({{0, offset, n}});
            submit(std::nullopt, true, blocks);
        }
        submit(compact ? std::make_optional(candidates_->narrow({{0, offset, n}})) : std::nullopt, false, positions);
    }
    const runtime::Tensor &positions() const { return positions_; }
    const runtime::Tensor &candidates() const { return candidates_; }

private:
    StatePlan plan_;
    int64_t block_;
    runtime::Tensor candidates_, positions_;
};
} // namespace infinilm::v2::deepseek_v41
