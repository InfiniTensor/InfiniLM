#pragma once

#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_unified_config.hpp"
#include "runtime/dtype.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::runtime {
class Runtime;
}
namespace infinilm::engine::distributed {
struct RankInfo;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

// Gemma4-Unified text attention. Unlike the generic dense Attention module this
// resolves head_dim, KV heads, RoPE geometry and sliding-window bounds per
// layer, and models the full-attention `attention_k_eq_v` path where V is
// derived from the K projection and no v_proj exists.
class Gemma4UnifiedAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAttention(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           ::infinilm::backends::AttentionBackend attention_backend,
                           const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    size_t layer_idx() const { return layer_idx_; }

private:
    infinilm::runtime::Tensor unit_rms_norm(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input) const;

    // Image prefill needs the upstream vision-block bidirectional mask, which
    // FlashAttention cannot express. This model-local path writes the layer's
    // K/V into the static cache and computes GEMM + mask + Softmax + GEMM.
    infinilm::runtime::Tensor image_prefill_attention(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &query,
        const infinilm::runtime::Tensor &key,
        const infinilm::runtime::Tensor &value,
        infinilm::global_state::ForwardContext &forward_context) const;

    Gemma4UnifiedLayerSpec spec_;
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    double rms_norm_eps_{1e-6};
    size_t num_attention_heads_{0};
    size_t layer_idx_{0};
    infinilm::runtime::Runtime *construction_owner_{nullptr};

    std::shared_ptr<infinilm::nn::Linear> q_proj_;
    std::shared_ptr<infinilm::nn::Linear> k_proj_;
    std::shared_ptr<infinilm::nn::Linear> v_proj_; // absent on full-attention layers
    std::shared_ptr<infinilm::nn::Linear> o_proj_;

    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;

    // Gemma4 uses an RMSNorm without a learned scale for values. The all-ones
    // vector is created locally and is deliberately not a checkpoint weight.
    infinilm::runtime::Tensor v_norm_weight_;

    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attention_;
};

} // namespace infinilm::models::gemma4_unified
