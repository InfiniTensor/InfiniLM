#pragma once

#include "../../backends/attention_backends.hpp"
#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"

#include "gemma4_unified_config.hpp"
#include "gemma4_unified_norm.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * Gemma 4 Unified attention.
 *
 * Aligned with `vllm/model_executor/models/gemma4.py::Gemma4Attention` and
 * `sglang/srt/models/gemma4_causal.py::Gemma4Attention`:
 *   - scaling = 1.0 (no 1/sqrt(head_dim)); Q/K norms provide the scaling,
 *   - Q and K RMSNorm carry learnable per-head weights, V RMSNorm does not,
 *   - sliding layers use a finite causal left window, full layers use -1/-1,
 *   - full layers use proportional (p-)RoPE with a smaller rotary dimension
 *     and a larger theta; sliding layers use default RoPE.
 */
class Gemma4UnifiedAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           const LayerGeometry &geometry);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> k_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> v_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> o_proj_;
    std::shared_ptr<Gemma4RMSNorm> q_norm_;
    std::shared_ptr<Gemma4RMSNorm> k_norm_;
    std::shared_ptr<Gemma4RMSNorm> v_norm_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;

    backends::AttentionBackend attention_backend_{backends::AttentionBackend::STATIC_ATTN};
    size_t layer_idx_{0};
    size_t hidden_size_{0};
    size_t head_dim_{0};
    size_t num_heads_{0};
    size_t num_kv_heads_{0};
    // `attention_k_eq_v` full layers ship no v_proj: V is the scale-less
    // V-norm of the raw K projection.
    bool k_eq_v_{false};
};

} // namespace infinilm::models::gemma4_unified
