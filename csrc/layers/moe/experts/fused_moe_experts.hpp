#pragma once

#include "../common/moe_types.hpp"

#include "../../../config/model_config.hpp"
#include "../../../weights/weights.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::engine::distributed {
struct RankInfo;
}

namespace infinilm::layers::moe {

struct EPConfig;

class FusedMoeExperts : public infinilm::weights::ModelWeights {
protected:
    infinilm::runtime::Device device_;

public:
    // The `reserved_experts` extra slots are allocated after the routed ones
    // and left unbound, so a caller can load (for example) a shared expert
    // straight into the routed expert tensors without copying them.
    FusedMoeExperts(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    const EPConfig &ep_config, size_t reserved_experts = 0);

    const MoeWeights &moe_weights() const;

    // Routed experts come first in `packed_w13` / `packed_w2`.
    size_t routed_experts() const { return num_local_experts_; }
    // [2 * `intermediate_per_partition`, hidden] of a reserved expert, laid out
    // exactly like a routed expert: gate rows first, then up rows.
    infinilm::runtime::Tensor reserved_gate_up(size_t index) const;
    // [hidden, `intermediate_per_partition`] of a reserved expert.
    infinilm::runtime::Tensor reserved_down(size_t index) const;
    // Tensor-parallel placement every expert weight of this object is sharded with.
    size_t expert_tp_rank() const { return expert_tp_rank_; }
    size_t expert_tp_size() const { return expert_tp_size_; }

protected:
    infinilm::weights::Weight w13_weight_;
    infinilm::weights::Weight w2_weight_;

    size_t num_experts_{0};
    size_t num_local_experts_{0};
    size_t reserved_experts_{0};
    size_t expert_tp_rank_{0};
    size_t expert_tp_size_{1};
    size_t hidden_size_{0};
    size_t intermediate_size_per_partition_{0};
    MoeWeights moe_weights_;
};

} // namespace infinilm::layers::moe
