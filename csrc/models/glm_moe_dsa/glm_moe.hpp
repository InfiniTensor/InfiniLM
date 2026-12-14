#pragma once
#include "../../config/model_config.hpp"
#include "../../layers/mlp/mlp.hpp"
#include "../../weights/weights.hpp"
#include "runtime/tensor.hpp"
#include <infiniccl/infiniccl.h>
#include <memory>
#include <optional>
#include <tuple>

namespace infinilm::models::glm_moe_dsa {

using GlmDenseMLP = infinilm::layers::mlp::MLP;

// Sigmoid-scored grouped top-k router (GLM `noaux_tc`): select experts by
// sigmoid(logits) + e_score_correction_bias, renormalize the top-k weights
// and scale by routed_scaling_factor. Provider: `infini::ops::GroupedTopk`.
class GlmTopKRouter : public infinilm::weights::ModelWeights {
public:
    GlmTopKRouter(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> model_config);
    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward(
        infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const;

protected:
    infinilm::weights::Weight weight_;
    infinilm::weights::Weight e_score_correction_bias_;
    infinilm::runtime::Tensor runtime_bias_;
    size_t num_experts_{0}, top_k_{0}, num_expert_group_{0}, topk_group_{0};
    bool renormalize_{false};
    double routed_scaling_factor_{1.0};
};

// Routed W4A8 experts. Checkpoint expert weights are int4-packed along K
// (int8 [N, K/2]) with per-out-channel fp32 scales [1, N]; the whole expert
// tensor is kept contiguous as [E, N, K/2] so the grouped GEMM providers
// (`W4a8GroupGemm`) can consume it directly. Expert intermediate dim is
// sharded by TP; outputs are all-reduced.
class GlmW4A8Experts : public infinilm::weights::ModelWeights {
public:
    GlmW4A8Experts(infinilm::runtime::Runtime &runtime,
                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                   const engine::distributed::RankInfo &rank_info);
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &topk_index,
                                      const infinilm::runtime::Tensor &topk_weights,
                                      std::optional<infinilm::runtime::Tensor> shared_output,
                                      bool is_decode) const;

protected:
    infinilm::runtime::Tensor w1_, s1_, w2_, s2_;
    size_t hidden_size_{0}, moe_intermediate_size_{0}, num_experts_{0}, top_k_{0}, tp_size_{1};
    infinicclComm_t communicator_{nullptr};
};

class GlmMoE : public infinilm::weights::ModelWeights {
public:
    GlmMoE(infinilm::runtime::Runtime &runtime,
           std::shared_ptr<infinilm::config::ModelConfig> model_config,
           size_t layer_idx,
           const engine::distributed::RankInfo &rank_info,
           backends::AttentionBackend attention_backend,
           const layers::moe::EPConfig &ep_config);
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      bool is_decode) const;

protected:
    std::shared_ptr<GlmTopKRouter> gate_;
    std::shared_ptr<GlmW4A8Experts> experts_;
    std::shared_ptr<GlmDenseMLP> shared_experts_;
    bool has_shared_experts_{false};
};

} // namespace infinilm::models::glm_moe_dsa
