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
 * @brief gemma4 自定义 DecoderLayer（4-norm + layer_scalar，S3 数值打通）。
 *
 * HF 结构（残差加在 norm 之后，与 qwen3 系"2-norm"相反）：
 *   residual = x
 *   x = in_ln(x) → self_attn → post_attn_ln(x) → x = residual + x
 *   residual = x
 *   x = pre_ff_ln(x) → mlp → post_ff_ln(x) → x = residual + x
 *   x = x * layer_scalar
 *
 * layer_scalar 是 [1] 标量权重：finalize 钩子把值读回宿主一次，
 * forward 用 Fill 广播常量相乘（避免依赖 Mul 的广播维度语义）。
 *
 * 权重树（checkpoint 原始键名）：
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

    // B2.8（预注册 2026-12-11）：链式接口——本层输入为上一层尾 4 合 1 产出的已归一化
    // 向量；返回 (scaled, next_normed)。next_input_norm_weight 为下一层 input_ln 权重
    // （最后一层传 final norm 权重，由 text 循环持有）。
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

    // layer_scalar 是 [1] 标量权重：加载完成后读回宿主（一次），供 forward 常量广播。
    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    size_t layer_idx() const { return layer_idx_; }

protected:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    infinilm::runtime::Tensor layer_scalar_; // 标量 [1]
    // P1-C：×layer_scalar 的常量缩放张量按形状缓存（decode 形状固定 → 只 Fill 一次；
    // prefill 形状变化时重建一次）。数值与逐次 Fill 位级一致。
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
