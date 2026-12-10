#pragma once

// Gemma4 attention: per-layer geometry (sliding/full), two RoPE variants,
// q/k RMSNorm and optional k_eq_v.  Modelled after qwen3_attention.hpp but
// deliberately custom: TextDecoderLayer cannot express these differences.

#include "gemma4_config.hpp"
#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/linear/fused_linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<config::ModelConfig> model_config,
                    size_t layer_idx,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;
#if defined(GEMMA4_CUSTOM_ATTN)
    infinilm::runtime::Tensor forward_custom_attention(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_reshaped,
        const infinilm::runtime::Tensor &k_reshaped,
        const infinilm::runtime::Tensor &v_reshaped,
        infinilm::global_state::ForwardContext &forward_context) const;
#endif

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        result.push_back(qkv_proj_);
        return result;
    }

    size_t layer_idx() const { return layer_idx_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_heads() const { return num_attention_heads_; }
    size_t num_kv_heads() const { return num_key_value_heads_; }

protected:
    // For full layers with v=k, v_dim==0 and v_proj_ stays null.
    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;

    ::infinilm::backends::AttentionBackend attention_backend_;
    size_t layer_idx_;
    size_t hidden_size_;
    size_t head_dim_;
    size_t num_attention_heads_;
    size_t num_key_value_heads_;
    bool sliding_;
    bool k_eq_v_;
    size_t cfg_sliding_window_ = 1024;
    infinilm::runtime::Device device_;
};

} // namespace infinilm::models::gemma4_unified
