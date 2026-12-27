#pragma once

#include "../qwen3/qwen3_attention.hpp"
#include "qwen3_moe_sparse_moe_block.hpp"
#include <memory>

namespace infinilm::models::qwen3_moe {

using Qwen3MoeAttention = qwen3::Qwen3Attention;

using Qwen3MoeDecoderLayer = infinilm::layers::causal_lm_templates::TextDecoderLayer<Qwen3MoeAttention, Qwen3MoeSparseMoeBlock>;

using Qwen3MoeModel = infinilm::layers::causal_lm_templates::TextModel<Qwen3MoeDecoderLayer>;

class Qwen3MoeForCausalLM : public infinilm::layers::causal_lm_templates::TextCausalLM<Qwen3MoeModel> {
public:
    Qwen3MoeForCausalLM(std::shared_ptr<config::ModelConfig> config, const infinicore::Device &device);
    Output forward(const Input &input) const override;

private:
    bool tp_vocab_;
};

std::shared_ptr<infinilm::config::ModelConfig> create_qwen3_moe_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::qwen3_moe
