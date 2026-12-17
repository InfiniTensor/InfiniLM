#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/base_linear.hpp"
#include "../../layers/moe/dispatcher/base_dispatcher.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::deepseek_v4 {
class DeepseekV4Expert : public weights::ModelWeights {
public:
    DeepseekV4Expert(runtime::Runtime &runtime, const config::ModelConfig &config, int tp_rank, int tp_size);
    std::vector<std::shared_ptr<weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        result.push_back(w13_);
        return result;
    }
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x) const;
    const nn::BaseLinear &gate_up() const { return *w13_; }
    const nn::BaseLinear &down() const { return *w2_; }

private:
    double limit_;
    std::shared_ptr<nn::BaseLinear> w13_, w2_;
};
class DeepseekV4PackedExperts : public weights::ModelWeights {
public:
    DeepseekV4PackedExperts(runtime::Runtime &runtime, const config::ModelConfig &config,
                            const layers::moe::ExpertPlacement &placement, int tp_rank, int tp_size);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x,
                            const runtime::Tensor &weights, const runtime::Tensor &ids,
                            const runtime::Tensor &expert_map, const DeepseekV4Expert *shared,
                            runtime::Tensor bytes, runtime::Tensor scales) const;

private:
    double limit_;
    runtime::Tensor w13_, w13_scale_, w2_, w2_scale_, route_indices_;
};
class DeepseekV4MoE : public weights::ModelWeights {
public:
    DeepseekV4MoE(runtime::Runtime &runtime, const config::ModelConfig &config, size_t layer,
                  const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x, const runtime::Tensor &ids, bool defer_reduce = false) const;

private:
    size_t experts_, topk_;
    double scale_;
    bool expert_tp_;
    runtime::Tensor gate_, bias_, table_;
    std::shared_ptr<DeepseekV4PackedExperts> packed_;
    std::shared_ptr<DeepseekV4Expert> shared_;
    layers::moe::ExpertPlacement placement_;
    std::shared_ptr<layers::moe::BaseDispatcher> dispatcher_;
    mutable layers::moe::MoeWorkspace workspace_;
};
} // namespace infinilm::models::deepseek_v4
#endif
