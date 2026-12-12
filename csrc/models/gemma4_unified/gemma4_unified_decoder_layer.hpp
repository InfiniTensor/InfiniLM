#pragma once

#include <memory>
#include <utility>

#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class RMSNorm;
class RoPE;
} // namespace infinilm::layers
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class Gemma4Attention;
class Gemma4GeGLUMLP;
class ProportionalRoPE;

/**
 * @brief gemma4 custom DecoderLayer (4 norms + layer_scalar, numerics brought
 *        up in S3).
 *
 * HF structure (the residual add happens after each norm, the opposite of
 * the qwen3-style "2-norm"):
 *   residual = x
 *   x = in_ln(x) -> self_attn -> post_attn_ln(x) -> x = residual + x
 *   residual = x
 *   x = pre_ff_ln(x) -> mlp -> post_ff_ln(x) -> x = residual + x
 *   x = x * layer_scalar
 *
 * layer_scalar is a [1] scalar weight: the finalize hook reads the value back
 * to the host once, and forward multiplies by a broadcast constant tensor
 * filled with it (avoiding any dependence on Mul broadcast-dimension
 * semantics).
 *
 * Weight tree (original checkpoint keys):
 *   input_layernorm.weight / post_attention_layernorm.weight
 *   pre_feedforward_layernorm.weight / post_feedforward_layernorm.weight
 *   layer_scalar
 *   self_attn.* / mlp.*
 */
class Gemma4DecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       size_t layer_idx,
                       const engine::distributed::RankInfo &rank,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config,
                       std::shared_ptr<infinilm::layers::RoPE> sliding_rope,
                       std::shared_ptr<ProportionalRoPE> global_rope);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    // B2.8 (pre-registered 2026-12-11): chained interface - this layer
    // consumes the normalized vector produced by the previous layer's
    // fused tail and returns (scaled, next_normed).
    // next_input_norm_weight is the next layer's input_ln weight (the last
    // layer passes the final norm weight, owned by the text loop).
    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward_first(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &next_input_norm_weight,
        infinilm::global_state::ForwardContext &forward_context) const;

    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward_chained(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &normed_input,
        const infinilm::runtime::Tensor &residual,
        const infinilm::runtime::Tensor &next_input_norm_weight,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor input_norm_weight() const;

    // layer_scalar is a [1] scalar weight, read back to the host once after
    // loading for the constant broadcast in forward.
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    size_t layer_idx() const { return layer_idx_; }

protected:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    infinilm::runtime::Tensor layer_scalar_; // scalar [1]
    // P1-C: the constant scale tensor for x*layer_scalar is cached per shape
    // (decode shapes are fixed, so Fill runs once; prefill shape changes
    // rebuild it once). The numerics are bit-identical to a per-call Fill.
    mutable infinilm::runtime::Tensor layer_scalar_scale_;
    std::shared_ptr<Gemma4Attention> self_attn_;
    std::shared_ptr<Gemma4GeGLUMLP> mlp_;
    size_t layer_idx_{0};
    double layer_scalar_value_{1.0};

private:
    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> run_core(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &normed_input,
        const infinilm::runtime::Tensor &residual,
        infinilm::global_state::ForwardContext &forward_context) const;

    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward_tail_from_core(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &normed_input,
        const infinilm::runtime::Tensor &residual,
        const infinilm::runtime::Tensor &next_input_norm_weight,
        infinilm::global_state::ForwardContext &forward_context) const;

    float rounded_layer_scalar(const infinilm::runtime::Tensor &like) const;
};

} // namespace infinilm::models::gemma4_unified
