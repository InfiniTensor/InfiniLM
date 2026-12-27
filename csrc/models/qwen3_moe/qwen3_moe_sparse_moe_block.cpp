#include "qwen3_moe_sparse_moe_block.hpp"

#include "../../layers/moe/ep/ep_config.hpp"

#include <string>

namespace infinilm::models::qwen3_moe {

namespace {
bool use_w8a8_experts(const config::ModelConfig &model, const infinicore::Device &device) {
    if (model.get_or<std::string>("model_type", "") != "qwen3_moe"
        || device.getType() != infinicore::Device::Type::ILUVATAR
        || model.get_quant_scheme() != quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8) {
        return false;
    }
    const auto &quant = model.get_ref("quantization_config");
    if (quant.value("format", "") != "iluvatar-mixed") {
        return false;
    }
    const auto &group = quant.at("config_groups").at("routed_experts");
    const auto &weights = group.at("weights");
    const auto &inputs = group.at("input_activations");
    if (group.at("iluvatar").at("gemm_format") != "NN"
        || weights.at("num_bits") != 8 || weights.at("type") != "int"
        || weights.at("strategy") != "channel" || weights.at("symmetric") != true || weights.at("dynamic") != false
        || inputs.at("num_bits") != 8 || inputs.at("type") != "int"
        || inputs.at("strategy") != "token" || inputs.at("symmetric") != true || inputs.at("dynamic") != true) {
        throw std::invalid_argument("Expected NN W8A8 experts with channel weights and dynamic token activations");
    }
    if (layers::moe::make_ep_config().backend != layers::moe::EPBackend::Disabled) {
        throw std::invalid_argument("Iluvatar W8A8 experts require tensor parallelism with EP disabled");
    }
    return true;
}
} // namespace

Qwen3MoeSparseMoeBlock::Qwen3MoeSparseMoeBlock(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                               const infinicore::Device &device)
    : Qwen3MoeSparseMoeBlock(model_config, 0, device) {
}

Qwen3MoeSparseMoeBlock::Qwen3MoeSparseMoeBlock(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                               size_t layer_idx,
                                               const infinicore::Device &device)
    : use_legacy_moe_(
          model_config->get_or<std::string>("model_type", "") == "qwen3_moe" && model_config->get_or<bool>("use_legacy_moe", false)) {
    const bool w8a8 = use_w8a8_experts(*model_config, device);
    if (use_legacy_moe_ || w8a8) {
        legacy_gate_ = this->register_module<Qwen3MoeTopKRouter>("gate", model_config, device);
        legacy_experts_ = this->register_module<Qwen3MoeExperts>("experts", model_config, device, w8a8);
    } else {
        gate_ = this->register_module<infinilm::layers::moe::TopKRouter>("gate", model_config, device);
        experts_ = this->register_module<infinilm::layers::moe::FusedMoeExperts>("experts", model_config, device);
        fused_moe_ = this->register_module<infinilm::layers::moe::FusedMoE>("fused_moe", model_config, device, layer_idx);
    }
}

infinicore::Tensor Qwen3MoeSparseMoeBlock::forward(const infinicore::Tensor &hidden_states) const {
    ASSERT(hidden_states->ndim() == 3);

    auto shape = hidden_states->shape();
    auto hidden_states_reshaped = hidden_states->view({shape[0] * shape[1], shape[2]});

    if (legacy_experts_) {
        auto [routing_weights, selected_experts] = legacy_gate_->forward(hidden_states_reshaped);
        auto final_hidden_states = legacy_experts_->forward(hidden_states_reshaped, selected_experts, routing_weights);
        return final_hidden_states->view({shape[0], shape[1], shape[2]});
    }

    auto [routing_weights, selected_experts] = gate_->forward(hidden_states_reshaped);
    infinilm::layers::moe::TopKOutput topk_output{
        routing_weights,
        selected_experts,
        infinicore::Tensor(),
    };

    auto final_hidden_states = fused_moe_->forward(
        hidden_states_reshaped,
        topk_output,
        experts_->moe_weights());

    return final_hidden_states->view({shape[0], shape[1], shape[2]});
}

} // namespace infinilm::models::qwen3_moe
