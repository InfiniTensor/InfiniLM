#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

/**
 * @brief gemma4 GeGLU MLP（S3 数值打通）。
 *
 * HF：down_proj( gelu_pytorch_tanh(gate_proj(x)) * up_proj(x) )，无 bias。
 * 激活用 infini::ops::Gelu + approximation="tanh"（框架 gpt2 同款用法，
 * 即 gelu_pytorch_tanh，与 HF hidden_activation 语义一致）。
 *
 * checkpoint 事实（E1 实测）：
 *   mlp.gate_proj.weight [intermediate, hidden]
 *   mlp.up_proj.weight   [intermediate, hidden]
 *   mlp.down_proj.weight [hidden, intermediate]
 */
class Gemma4GeGLUMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4GeGLUMLP(infinilm::runtime::Runtime &runtime,
                   std::shared_ptr<infinilm::config::ModelConfig> model_config,
                   size_t layer_idx,
                   const engine::distributed::RankInfo &rank,
                   backends::AttentionBackend attention_backend,
                   const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

    size_t hidden_size() const { return hidden_size_; }
    size_t intermediate_size() const { return intermediate_size_; }

protected:
    // B2.5（预注册 2026-12-10）：gate/up 合并单 GEMM（qwen3_next 同款
    // GateUpParallelLinear；checkpoint 键名 gate_proj/up_proj 加载时合并，
    // 权重树键名不变）。
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;

    size_t hidden_size_{0};
    size_t intermediate_size_{0};
};

} // namespace infinilm::models::gemma4_unified
