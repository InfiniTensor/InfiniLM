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
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        return result;
    }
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

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;
    void set_kv_producer(const Gemma4Attention *producer) { kv_producer_ = producer; }
    void set_has_kv_consumers(bool v) { has_kv_consumers_ = v; }
    const infinilm::runtime::Tensor &last_key() const { return last_key_; }
    const infinilm::runtime::Tensor &last_value() const { return last_value_; }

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
    bool has_kv_consumers_{false};
    size_t sliding_window_;
    backends::AttentionBackend attention_backend_;

    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> k_proj_;
    infinilm::runtime::Tensor qk_weight_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_weight_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    const Gemma4Attention *kv_producer_{nullptr};
    mutable infinilm::runtime::Tensor last_key_;
    mutable infinilm::runtime::Tensor last_value_;
};

} // namespace infinilm::models::gemma4
