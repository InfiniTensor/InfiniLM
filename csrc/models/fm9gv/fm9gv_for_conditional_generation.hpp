#pragma once

#include "../infinilm_model.hpp"
#include "../models_registry.hpp"
#include "batch_graph.hpp"

namespace infinilm::models::fm9gv {

// Converted FM9GVText checkpoint. Graphs and their KV buffers are rank-local.
class FM9GVForConditionalGeneration final : public InfinilmModel, public engine::PagedPlanProvider {
public:
    FM9GVForConditionalGeneration(runtime::Runtime &runtime,
                                  std::shared_ptr<config::ModelConfig> config,
                                  const engine::distributed::RankInfo &rank,
                                  backends::AttentionBackend backend,
                                  const layers::moe::EPConfig &ep);
    void process_weights_after_loading(runtime::Runtime &, bool) override;
    Output forward(const Input &input, global_state::ForwardContext &context) const override;
    std::unique_ptr<engine::PagedPlan> prepare_paged_plan(runtime::Runtime &runtime, size_t batch) const override;
    void reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &,
                     backends::AttentionBackend, const engine::distributed::RankInfo &) override;

private:
    std::shared_ptr<BatchGraph> graph_;
};
} // namespace infinilm::models::fm9gv
