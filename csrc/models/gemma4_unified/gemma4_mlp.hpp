#pragma once

// Gemma4 MLP: SwiGLU-style gate/up/down with GELU (pytorch_tanh) activation.
// Formula: down_proj( gelu_tanh(gate_proj(x)) * up_proj(x) )
// HF reference: /data/ref/t_model.py Gemma4UnifiedTextMLP (line 436).
// The framework MLP uses SiLU, so a dedicated module is required.

#include "../../weights/weights.hpp"
#include "../../config/model_config.hpp"
#include "../../backends/attention_backends.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/linear/fused_linear.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4MLP : public infinilm::weights::ModelWeights {
public:
    Gemma4MLP(infinilm::runtime::Runtime &runtime,
              std::shared_ptr<config::ModelConfig> model_config,
              size_t layer_idx,
              const engine::distributed::RankInfo &rank_info,
              backends::AttentionBackend attention_backend,
              const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &hidden_states) const;

protected:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;
    size_t hidden_size_{0};
    size_t intermediate_size_{0};
};

} // namespace infinilm::models::gemma4_unified
