#include "../../models/models_registry.hpp"
#pragma once

#include "common/moe_types.hpp"
#include "dispatcher/base_dispatcher.hpp"
#include "runner/cuda_fused_moe_runner.hpp"

#include "../../config/model_config.hpp"
#include "../../weights/weights.hpp"

#include <memory>

namespace infinilm::layers::moe {

class FusedMoE final : public infinilm::weights::ModelWeights {
public:
    // `extra_local_experts` appends always-local experts (for example a shared
    // expert folded into the routed ones) to the runner's expert range. Only
    // valid with a disabled EP backend.
    FusedMoE(infinilm::runtime::Runtime &, std::shared_ptr<config::ModelConfig>,
             const engine::distributed::RankInfo &, const EPConfig &, size_t layer_id = 0,
             size_t extra_local_experts = 0, bool fused_decode = false);

    // W8A8 returns an owned output. Dense output borrows workspace storage.
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const TopKOutput &topk_output,
                                      const MoeWeights &weights) const;

private:
    infinilm::runtime::Runtime *runtime_borrowed_{nullptr}; // Borrowed; dispatcher retains legitimate shared owner.
    std::shared_ptr<BaseDispatcher> dispatcher_;
    std::shared_ptr<CudaFusedMoeRunner> runner_;
    mutable MoeWorkspace workspace_;
};

} // namespace infinilm::layers::moe
