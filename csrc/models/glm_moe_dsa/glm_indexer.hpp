#pragma once

#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../weights/weights.hpp"
#include "runtime/tensor.hpp"

#include <infiniccl.h>

#include <cstddef>
#include <memory>

namespace infinilm::global_state {
struct ForwardContext;
}

namespace infinilm::models::glm_moe_dsa {

// GLM-5.2 DSA indexer. Projects the normed low-rank query and hidden state
// into block-sparse top-k indices; the result is shared by the MLA layers.
class GlmIndexer : public infinilm::weights::ModelWeights {
public:
    GlmIndexer(infinilm::runtime::Runtime &runtime,
               std::shared_ptr<infinilm::config::ModelConfig> model_config,
               size_t layer_idx,
               const engine::distributed::RankInfo &rank_info);

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    void forward(infinilm::runtime::Runtime &runtime,
                 const infinilm::runtime::Tensor &hidden_states,
                 const infinilm::runtime::Tensor &q_lora,
                 const infinilm::runtime::Tensor &positions,
                 const infinilm::runtime::Tensor &topk_indices,
                 infinilm::global_state::ForwardContext &forward_context) const;

private:
    void sync_topk_indices_(infinilm::runtime::Runtime &runtime,
                            const infinilm::runtime::Tensor &topk_indices) const;

    size_t layer_idx_{0};
    size_t num_heads_{0};
    size_t head_dim_{0};
    size_t rope_dim_{0};
    size_t topk_tokens_{0};
    float weights_scale_{1.0f};
    int tp_rank_{0};
    int tp_size_{1};
    infinicclComm_t communicator_{nullptr};

    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> wq_b_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> wk_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> weights_proj_;
    std::shared_ptr<infinilm::layers::LayerNorm> k_norm_;
    std::shared_ptr<infinilm::layers::RoPE> rotary_emb_;
    infinilm::runtime::Tensor cos_sin_cache_;
    // Fused [head_dim + num_heads, hidden_size] BF16 projection combining dequantized wk and weights_proj.
    mutable infinilm::runtime::Tensor fused_wk_weights_weight_;
};

} // namespace infinilm::models::glm_moe_dsa
