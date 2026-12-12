#pragma once
#include "../../../weights/weights.hpp"

#include "../../../config/model_config.hpp"
#include "../../common_modules.hpp"

#include <cstddef>
#include <memory>
#include <tuple>

namespace infinilm::layers::moe {

enum class TopKRouterBackend {
    Softmax,
    Sigmoid,
    FusedGate,
};

class TopKRouter : public infinilm::weights::ModelWeights {
protected:
    infinilm::runtime::Device device_;

public:
    TopKRouter(infinilm::runtime::Runtime &runtime,
               std::shared_ptr<infinilm::config::ModelConfig> model_config);

    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward(infinilm::runtime::Runtime &runtime,
                                                                             const infinilm::runtime::Tensor &hidden_states) const;

    infinilm::runtime::Tensor weight_tensor() const { return weight_.tensor(); }
    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> route_logits(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &router_logits) const;

    // TopkSoftmax plus the always-selected shared expert as the last routing
    // column, in one launch. Requires the warp-kernel shape family.
    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor,
               infinilm::runtime::Tensor>
    route_logits_shared(infinilm::runtime::Runtime &runtime,
                        const infinilm::runtime::Tensor &router_logits,
                        const infinilm::runtime::Tensor &shared_logit,
                        int64_t shared_expert) const;
    bool can_route_shared() const {
        return router_backend_ == TopKRouterBackend::Softmax &&
               !use_correction_bias_ && num_experts_per_tok_ <= 16 &&
               num_experts_ <= 256;
    }

protected:
    infinilm::weights::Weight weight_;
    infinilm::weights::Weight e_score_correction_bias_;

    size_t num_experts_{0};
    size_t num_experts_per_tok_{0};
    size_t num_expert_group_{0};
    size_t topk_group_{0};
    size_t num_fused_shared_experts_{0};
    float routed_scaling_factor_{1.0f};
    float moe_softcapping_{0.0f};
    bool norm_topk_prob_{false};
    bool apply_routed_scaling_factor_on_output_{false};
    bool use_correction_bias_{false};
    TopKRouterBackend router_backend_{TopKRouterBackend::Softmax};
};

} // namespace infinilm::layers::moe
