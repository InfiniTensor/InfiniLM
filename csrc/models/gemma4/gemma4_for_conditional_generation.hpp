#pragma once

// Gemma 4 条件生成模型（配置驱动注册 model_type=gemma4，不侵入 model_factory 与公共 TextCausalLM）

#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_config.hpp"
#include <memory>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

// 单层解码器：完整覆盖 Hybrid Sliding/Full Attention、p-RoPE、Unified K=V、KV 跨层共享、双倍宽 MLP、PLE 与 MoE
class Gemma4TextDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4TextDecoderLayer(infinilm::runtime::Runtime &runtime,
                           const Gemma4TextConfig &cfg,
                           size_t layer_idx,
                           infinilm::runtime::DataType dtype,
                           const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_ids,
        const infinilm::runtime::Tensor &cos_sin_cache,
        const infinilm::runtime::Tensor *per_layer_input,
        std::unordered_map<std::string, std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>> &shared_kv_states,
        size_t past_len,
        global_state::ForwardContext &forward_context) const;

private:
    size_t layer_idx_{0};
    std::string layer_type_;
    bool is_sliding_{true};
    bool is_kv_shared_{false};
    bool k_eq_v_{false};
    bool enable_ple_{false};
    bool enable_moe_{false};
    size_t head_dim_{256};
    size_t kv_heads_{1};
    size_t num_heads_{8};
    size_t sliding_window_{512};
    size_t hidden_size_{0};
    double rms_norm_eps_{1e-6};

    infinilm::runtime::Tensor v_norm_ones_; // 无权重 v_norm（with_scale=False）复用的全 1 设备缓冲区
    infinilm::weights::Weight layer_scalar_;
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> k_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> o_proj_;

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> gate_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> up_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> down_proj_;

    // PLE 专属子层（仅 E2B / E4B 启用）
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;

    // MoE 专属权重（仅 26B-A4B 启用）
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> router_proj_;
    infinilm::weights::Weight router_scale_;
    infinilm::weights::Weight router_per_expert_scale_;
    infinilm::weights::Weight experts_gate_up_proj_;
    infinilm::weights::Weight experts_down_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_2_;
};

class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    const Gemma4TextConfig &cfg,
                    infinilm::runtime::DataType dtype,
                    const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return embed_tokens_->weight(); }

private:
    Gemma4TextConfig cfg_;
    infinilm::runtime::DataType dtype_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    std::vector<std::shared_ptr<Gemma4TextDecoderLayer>> layers_;

    // 预计算设备侧 cos_sin_cache（sliding 与 full/p-RoPE 各一份）
    infinilm::runtime::Tensor sliding_cos_sin_cache_;
    infinilm::runtime::Tensor full_cos_sin_cache_;
    infinilm::runtime::Tensor embed_scale_buf_;

    // PLE 全局投影与词表（仅 E2B / E4B）
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;
    infinilm::runtime::Tensor ple_embed_scale_buf_;
    infinilm::runtime::Tensor ple_proj_scale_buf_;
    infinilm::runtime::Tensor ple_combine_scale_buf_;
};

class Gemma4Model : public infinilm::weights::ModelWeights {
public:
    Gemma4Model(infinilm::runtime::Runtime &runtime,
                const Gemma4Config &cfg,
                infinilm::runtime::DataType dtype,
                const engine::distributed::RankInfo &rank);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens_weight() const { return language_model_->embed_tokens_weight(); }

private:
    Gemma4Config cfg_;
    std::shared_ptr<Gemma4TextModel> language_model_;
};

class Gemma4ForConditionalGeneration : public InfinilmModel {
public:
    Gemma4ForConditionalGeneration(infinilm::runtime::Runtime &runtime,
                                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                   const engine::distributed::RankInfo &rank,
                                   backends::AttentionBackend attention_backend,
                                   const layers::moe::EPConfig &ep);

    Output forward(const Input &input, global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

private:
    Gemma4Config cfg_;
    std::shared_ptr<Gemma4Model> model_;
    infinilm::runtime::Tensor softcap_inv_2_buf_; // 2.0 / cap
    infinilm::runtime::Tensor softcap_2_buf_;     // 2.0 * cap
    infinilm::runtime::Tensor softcap_neg_buf_;   // -cap
};

} // namespace infinilm::models::gemma4
