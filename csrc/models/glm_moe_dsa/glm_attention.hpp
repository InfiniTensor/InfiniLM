#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
#include "../../layers/attention/attention.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "glm_indexer.hpp"
#include "runtime/tensor.hpp"

#include <memory>

namespace infinilm::models::glm_moe_dsa {

class GlmMLAAttention : public infinilm::weights::ModelWeights {
public:
    GlmMLAAttention(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    size_t layer_idx,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend);

    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (fused_qkv_a_proj_) {
            result.push_back(fused_qkv_a_proj_);
        }
        return result;
    }

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    infinilm::runtime::Tensor forward_static_(const infinilm::runtime::Tensor &positions,
                                              const infinilm::runtime::Tensor &hidden_states,
                                              infinilm::global_state::ForwardContext &forward_context) const;
    infinilm::runtime::Tensor forward_paged_(const infinilm::runtime::Tensor &positions,
                                             const infinilm::runtime::Tensor &hidden_states,
                                             infinilm::global_state::ForwardContext &forward_context) const;
    infinilm::runtime::Tensor forward_fast_(const infinilm::runtime::Tensor &positions,
                                            const infinilm::runtime::Tensor &hidden_states,
                                            infinilm::global_state::ForwardContext &forward_context) const;
    infinilm::runtime::Tensor position_ids_for_rope_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &position_ids) const;
    infinilm::runtime::Tensor kv_b_weight_3d_(infinilm::runtime::Runtime &runtime) const;
    void dequantize_kv_b_(infinilm::runtime::Runtime &runtime) const;
    infinilm::runtime::Tensor project_q_nope_to_latent_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &q_nope) const;
    infinilm::runtime::Tensor project_latent_to_value_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &attn_output,
                                                       size_t batch_size,
                                                       size_t seq_len) const;

    size_t layer_idx_{0};
    size_t tp_size_{1};
    size_t hidden_size_{0};
    size_t q_lora_rank_{0};
    size_t num_attention_heads_{0};
    size_t qk_nope_head_dim_{0};
    size_t qk_rope_head_dim_{0};
    size_t q_head_dim_{0};
    size_t v_head_dim_{0};
    size_t kv_lora_rank_{0};
    size_t mla_head_dim_{0};
    float softmax_scale_{1.0f};
    infinilm::backends::AttentionBackend attention_backend_;

    // GLM MLA adds a low-rank query path: q_a_proj [q_lora_rank, hidden] ->
    // q_a_layernorm -> q_b_proj [heads * q_head_dim, q_lora_rank].
    std::shared_ptr<infinilm::layers::linear::MergedReplicatedLinear> fused_qkv_a_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_a_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_a_layernorm_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_b_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> kv_a_proj_with_mqa_;
    std::shared_ptr<infinilm::layers::RMSNorm> kv_a_layernorm_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> kv_b_proj_;
    // kv_b is consumed as a bf16 [heads, nope + v, kv_lora] matrix by the MLA
    // per-head projections; built once from the (possibly int8) checkpoint weight.
    mutable infinilm::runtime::Tensor kv_b_dequant_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;

    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> latent_attn_;
    bool use_fast_attention_{false};
    bool use_dense_mla_{false};
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> fast_attn_;
    infinilm::weights::Weight kv_cache_k_scale_;
    infinilm::weights::Weight kv_cache_v_scale_;

    // GLM DSA sparse path. `skip_topk_` reuses the indices produced by the
    // previous full indexer layer (`indexer_types[layer] == "shared"`).
    bool use_sparse_{false};
    bool skip_topk_{false};
    std::shared_ptr<GlmIndexer> indexer_;
};

} // namespace infinilm::models::glm_moe_dsa
