#include "gemma4_text_model.hpp"

#include "../../models/models_registry.hpp"
#include "gemma4_config.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

Gemma4TextModel::Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend,
                                 const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        Gemma4TextConfig cfg(model_config);
        hidden_size_ = cfg.hidden_size();
        const auto dtype = model_config->get_dtype();

        embed_tokens_ = this->bind_child(
            "embed_tokens",
            std::make_shared<infinilm::layers::Embedding>(
                runtime, cfg.vocab_size(), hidden_size_, std::nullopt, dtype));

        layers_.reserve(cfg.num_layers());
        for (size_t i = 0; i < cfg.num_layers(); ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4DecoderLayer>(
                    runtime, model_config, i, rank_info, attention_backend, ep_config)));
        }
        norm_ = this->bind_child(
            "norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size_, cfg.rms_norm_eps(), dtype));

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4TextModel::embed_tokens(
    const infinilm::runtime::Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    return embed_tokens_->forward(*forward_context.runtime, input_ids);
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!forward_context.runtime) {
        throw std::invalid_argument("Gemma4TextModel forward requires an explicit Runtime");
    }
    auto positions = input.position_ids.value();
    auto hidden = embed_tokens_->forward(*forward_context.runtime, input.input_ids.value());
    return forward_hidden(positions, std::move(hidden), forward_context);
}

infinilm::runtime::Tensor Gemma4TextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &position_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    return forward_hidden(position_ids, inputs_embeds, forward_context);
}

infinilm::runtime::Tensor Gemma4TextModel::forward_hidden(
    const infinilm::runtime::Tensor &positions,
    infinilm::runtime::Tensor hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    for (const auto &layer : layers_) {
        hidden_states = layer->forward(positions, hidden_states, forward_context);
    }
    return norm_->forward(*forward_context.runtime, hidden_states);
}

} // namespace infinilm::models::gemma4_unified
