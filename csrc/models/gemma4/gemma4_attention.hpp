#pragma once

#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include <memory>

namespace infinilm::models::gemma4 {

class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    size_t layer_idx,
                    const Gemma4LayerSpec &layer_spec,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    infinilm::runtime::Device device_;
    size_t layer_idx_;
    size_t hidden_size_;
    size_t num_attention_heads_;
    size_t num_key_value_heads_;
    size_t head_dim_;
    double rms_norm_eps_;
    bool is_sliding_;
    bool is_kv_shared_;
    bool has_v_proj_;
    size_t sliding_window_;
    backends::AttentionBackend attention_backend_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_weight_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
};

} // namespace infinilm::models::gemma4
