#pragma once

#include "../qwen3/qwen3_attention.hpp"
#include "qwen3_moe_sparse_moe_block.hpp"
#include <memory>

namespace infinilm::models::qwen3_moe {

using Qwen3MoeAttention = qwen3::Qwen3Attention;

using Qwen3MoeDecoderLayer = infinilm::layers::causal_lm_templates::TextDecoderLayer<Qwen3MoeAttention, Qwen3MoeSparseMoeBlock>;

using Qwen3MoeModel = infinilm::layers::causal_lm_templates::TextModel<Qwen3MoeDecoderLayer, true>;

class Qwen3MoeForCausalLM final : public layers::causal_lm_templates::TextCausalLM<Qwen3MoeModel> {
public:
    Qwen3MoeForCausalLM(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> config,
                        const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input, global_state::ForwardContext &context) const override;

private:
    infinicclComm_t head_comm_{nullptr};
    size_t first_row_{0};
    size_t rows_{0};
    runtime::Tensor zeros_;
};

std::shared_ptr<infinilm::config::ModelConfig> create_qwen3_moe_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::qwen3_moe

static_assert(std::is_constructible_v<infinilm::models::qwen3_moe::Qwen3MoeForCausalLM,
                                      infinilm::runtime::Runtime &, std::shared_ptr<infinilm::config::ModelConfig>,
                                      const infinilm::engine::distributed::RankInfo &, infinilm::backends::AttentionBackend,
                                      const infinilm::layers::moe::EPConfig &>,
              "Qwen3MoE selected constructor must consume explicit resources");
