#include "qwen3_moe_for_causal_lm.hpp"
#include "../models_registry.hpp"
#include "infinicore/ops/distributed/allgather.hpp"
#include "infinicore/ops/linear.hpp"

#include <stdexcept>
#include <string>

namespace infinilm::models::qwen3_moe {

Qwen3MoeForCausalLM::Qwen3MoeForCausalLM(std::shared_ptr<config::ModelConfig> config, const infinicore::Device &device)
    : TextCausalLM(config, device), tp_vocab_(config->get_or<bool>("tp_vocab_projection", false)) {}

InfinilmModel::Output Qwen3MoeForCausalLM::forward(const Input &input) const {
    using namespace infinicore;
    if (!tp_vocab_ || input.sample_all_positions || !input.input_ids || (*input.input_ids)->numel() != 1) {
        return TextCausalLM::forward(input);
    }
    const auto &rank = global_state::get_tensor_model_parallel_rank_info();
    if (rank.device.getType() != Device::Type::ILUVATAR || rank.pp_size != 1 || rank.tp_size != 16
        || !rank.comm || global_state::get_infinilm_config().pre_transpose) {
        return TextCausalLM::forward(input);
    }
    const auto weight = lm_head_->weight();
    constexpr size_t vocab = 151936;
    if (!weight || weight->dtype() != DataType::BF16 || !weight->is_contiguous()
        || weight->shape() != Shape{vocab, 4096}) {
        return TextCausalLM::forward(input);
    }

    // Keep the replicated checkpoint. With one token, rank order is vocabulary order.
    auto hidden = model_->forward(input);
    const size_t rows = vocab / rank.tp_size;
    auto shard = weight->narrow({{0, rank.tp_rank * rows, rows}});
    auto local = op::linear(hidden, shard, std::nullopt, lm_head_->alpha());
    auto logits = op::distributed::allgather(local, rank.tp_size, rank.comm);
    return {logits->view({1, 1, vocab}), hidden};
}

std::shared_ptr<infinilm::config::ModelConfig> create_qwen3_moe_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if ("qwen3_moe" != model_type) {
        throw std::runtime_error("create_qwen3_moe_model_config: model_type is not qwen3_moe");
    }
    return model_config;
}

} // namespace infinilm::models::qwen3_moe

namespace {
INFINILM_REGISTER_CAUSAL_LM_MODEL(
    qwen3_moe,
    infinilm::models::qwen3_moe::Qwen3MoeForCausalLM,
    infinilm::models::qwen3_moe::create_qwen3_moe_model_config);
} // namespace
