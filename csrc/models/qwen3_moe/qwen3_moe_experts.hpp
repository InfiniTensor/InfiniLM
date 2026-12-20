#include "../models_registry.hpp"
#pragma once

#include "../../layers/moe/common/moe_types.hpp"
#include "ascend_expert_layout.hpp"

#include "../../weights/weights.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::config {
class ModelConfig;
}

namespace infinilm::models::qwen3_moe {

class Qwen3MoeExperts : public infinilm::weights::ModelWeights {
public:
    Qwen3MoeExperts(infinilm::runtime::Runtime &, std::shared_ptr<config::ModelConfig>,
                    const engine::distributed::RankInfo &, const layers::moe::EPConfig &, size_t layer_idx);

    infinilm::layers::moe::MoeWeights moe_weights(infinilm::runtime::Runtime &runtime) const;

    const AscendExpertLayout &ascend_layout() const { return ascend_layout_; }

    void process_weights_after_loading(infinilm::runtime::Runtime &, bool pre_transpose) override;
    size_t intermediate_size() const { return intermediate_size_per_partition_; }
    bool uses_grouped_ep() const { return grouped_ep_; }
    bool quantized() const { return static_cast<bool>(gate_up_scale_); }
    const auto &gate_up_scale() const { return gate_up_bf16_; }
    const auto &down_scale() const { return down_bf16_; }

protected:
    infinilm::runtime::Tensor gate_up_scale_, down_scale_;
    infinilm::runtime::Tensor gate_up_bf16_, down_bf16_;
    bool grouped_ep_{false};
    AscendExpertLayout ascend_layout_{};
    infinilm::weights::Weight w1_;
    infinilm::weights::Weight w2_;

    size_t num_experts_per_tok_{0};
    size_t num_experts_{0};
    size_t hidden_size_{0};
    size_t intermediate_size_per_partition_{0};
    int tp_size_{1};
};

} // namespace infinilm::models::qwen3_moe
