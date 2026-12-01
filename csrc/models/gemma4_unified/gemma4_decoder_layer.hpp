#pragma once

// Gemma4 decoder layer.  Custom (not TextDecoderLayer) because HF applies:
//   residual = h
//   h = input_layernorm(h); h = attn(h); h = post_attention_layernorm(h)
//   h = residual + h
//   residual = h
//   h = pre_feedforward_layernorm(h); h = mlp(h); h = post_feedforward_layernorm(h)
//   h = residual + h
//   h = h * layer_scalar        <-- extra per-layer rescale
// Four RMSNorm modules + layer_scalar; TextDecoderLayer only has two norms.
// Source: /data/ref/t_model.py lines 455-505.

#include "gemma4_attention.hpp"
#include "gemma4_mlp.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4DecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<config::ModelConfig> model_config,
                       size_t layer_idx,
                       const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    size_t layer_idx() const { return layer_idx_; }

protected:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4Attention> self_attn_;
    std::shared_ptr<Gemma4MLP> mlp_;
    infinilm::weights::Weight layer_scalar_;  // checkpoint key: layer_scalar [1]
    size_t layer_idx_;
};

} // namespace infinilm::models::gemma4_unified
