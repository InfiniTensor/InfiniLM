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
 * @brief gemma4 GeGLU MLP (numerics brought up in S3).
 *
 * HF: down_proj(gelu_pytorch_tanh(gate_proj(x)) * up_proj(x)), no bias.
 * The activation uses infini::ops::Gelu with approximation="tanh" (the same
 * usage as the framework gpt2 model, i.e. gelu_pytorch_tanh, matching the HF
 * hidden_activation semantics).
 *
 * Checkpoint facts (measured in E1):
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
    // GateUpParallelLinear participates in post-load processing through
    // loading_children() (mirrors qwen3_next_sparse_moe_block and this
    // model's qkv_proj handling; without this the MLP would miss the
    // pre_transpose / quant preparation hooks).
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = infinilm::weights::ModelWeights::loading_children();
        if (gate_up_proj_) {
            result.push_back(gate_up_proj_);
        }
        return result;
    }

    // B2.5 (pre-registered 2026-12-10): gate/up merged into a single GEMM
    // (the GateUpParallelLinear used by qwen3_next; the checkpoint keys
    // gate_proj/up_proj are merged at load time and the weight-tree keys stay
    // unchanged).
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> down_proj_;

    size_t hidden_size_{0};
    size_t intermediate_size_{0};
};

} // namespace infinilm::models::gemma4_unified
