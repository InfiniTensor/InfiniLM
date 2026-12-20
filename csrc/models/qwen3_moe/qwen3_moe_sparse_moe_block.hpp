#pragma once
#include "../../weights/weights.hpp"

#include "../../config/model_config.hpp"
#include "../../layers/moe/fused_moe.hpp"
#include "qwen3_moe_experts.hpp"
#include "qwen3_moe_topk_router.hpp"

#include <cstddef>
#include <memory>
#include <string>

namespace infinilm::models::qwen3_moe {

class Qwen3MoeSparseMoeBlock final : public infinilm::weights::ModelWeights {
public:
    Qwen3MoeSparseMoeBlock(infinilm::runtime::Runtime &, std::shared_ptr<config::ModelConfig>, size_t,
                           const engine::distributed::RankInfo &, backends::AttentionBackend, const layers::moe::EPConfig &);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    infinilm::runtime::Tensor forward_ascend(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states) const;

    infinilm::runtime::Tensor forward_prefill(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &tokens,
        const infinilm::runtime::Tensor &scores,
        const infinilm::runtime::Tensor &ids,
        const infinilm::layers::moe::MoeWeights &weights) const;
    infinilm::runtime::Tensor compute_experts(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &tokens,
        const infinilm::runtime::Tensor &counts,
        const infinilm::layers::moe::MoeWeights &weights) const;

    std::string ascend_group_;
    infinicclComm_t ascend_comm_ = nullptr;
    int64_t ep_size_ = 1;
    int64_t ep_rank_ = 0;
    int64_t expert_count_ = 0;
    size_t top_k_ = 0;
    std::shared_ptr<Qwen3MoeTopKRouter> gate_;
    std::shared_ptr<Qwen3MoeExperts> experts_;
    std::shared_ptr<infinilm::layers::moe::FusedMoE> fused_moe_;
};

} // namespace infinilm::models::qwen3_moe
