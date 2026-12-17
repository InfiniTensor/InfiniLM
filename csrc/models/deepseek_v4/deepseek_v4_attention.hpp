#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/base_linear.hpp"
#include "deepseek_v4_indexer.hpp"

#include <map>

namespace infinilm::models::deepseek_v4 {
struct MlaSchedule {
    runtime::Tensor lengths, metadata, splits;
    std::optional<runtime::Tensor> extra_lengths;
};
// One schedule per compression ratio and decoder chunk in a forward.
using MlaSchedules = std::map<std::pair<size_t, size_t>, MlaSchedule>;

class DeepseekV4Attention : public weights::ModelWeights {
public:
    DeepseekV4Attention(runtime::Runtime &runtime, const config::ModelConfig &config, size_t layer,
                        const engine::distributed::RankInfo &rank);
    std::vector<std::shared_ptr<weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        result.push_back(wqkv_a_);
        return result;
    }
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x,
                            const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4LayerState *> &states,
                            const std::vector<runtime::Tensor> &positions, const runtime::Tensor &query_positions, const runtime::Tensor &table,
                            size_t sequence, size_t offset, MlaSchedules &schedules) const;
    runtime::Tensor forward_prepared(runtime::Runtime &runtime, const runtime::Tensor &x,
                                     DecodeGraphPlan &plan, size_t layer, const runtime::Tensor &table, MlaSchedules &schedules,
                                     bool defer_reduce = false, const DeepseekV4QueryInput &packed = {}) const;
    bool accepts_packed_input() const;
    size_t ratio() const { return ratio_; }

private:
    struct Projection {
        runtime::Tensor query, raw, compressed;
        DeepseekV4Indexer::Projection indexed;
        bool pools_stored{false};
    };
    Projection project(runtime::Runtime &runtime, const runtime::Tensor &x, const runtime::Tensor &positions,
                       const runtime::Tensor &table, bool select, const DecodeGraphPlan *plan = nullptr,
                       const runtime::Tensor &raw_cache = {}, const DeepseekV4QueryInput &packed = {}, size_t layer = 0) const;
    runtime::Tensor output_projection(runtime::Runtime &runtime, runtime::Tensor out,
                                      const runtime::Tensor &positions, const runtime::Tensor &table, bool defer_reduce = false) const;
    size_t heads_, groups_, o_rank_, ratio_, window_;
    double eps_;
    infinicclComm_t communicator_;
    runtime::Tensor q_norm_, kv_norm_, wo_a_, wo_a_scale_, sink_, compressor_proj_;
    std::shared_ptr<nn::BaseLinear> wqkv_a_, wq_b_, wo_b_;
    std::shared_ptr<DeepseekV4Compressor> compressor_;
    std::shared_ptr<DeepseekV4Indexer> indexer_;
};
} // namespace infinilm::models::deepseek_v4
#endif
