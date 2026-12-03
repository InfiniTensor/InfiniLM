#pragma once

#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_config.hpp"
#include "gemma4_unified_norm.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4_unified {

/** One Gemma 4 decoder layer (dense MLP, no PLE / MoE in the unified variant). */
class Gemma4UnifiedDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedDecoderLayer(infinilm::runtime::Runtime &runtime,
                              std::shared_ptr<infinilm::config::ModelConfig> model_config,
                              size_t layer_idx,
                              const engine::distributed::RankInfo &rank_info,
                              backends::AttentionBackend attention_backend,
                              const LayerGeometry &geometry);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    std::shared_ptr<Gemma4RMSNorm> input_layernorm_;
    std::shared_ptr<Gemma4RMSNorm> post_attention_layernorm_;
    std::shared_ptr<Gemma4RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<Gemma4RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4UnifiedAttention> self_attn_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> down_proj_;
    infinilm::weights::Weight layer_scalar_;
};

/** Decoder-only Gemma 4 Unified backbone (without the LM head). */
class Gemma4UnifiedTextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedTextModel(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             const infinilm::runtime::Tensor &position_ids,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens(const infinilm::runtime::Tensor &input_ids,
                                           infinilm::global_state::ForwardContext &forward_context) const;

private:
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4UnifiedDecoderLayer>> layers_;
    std::shared_ptr<Gemma4RMSNorm> norm_;
    infinilm::runtime::Tensor embed_scale_;
    size_t hidden_size_{0};
};

} // namespace infinilm::models::gemma4_unified
