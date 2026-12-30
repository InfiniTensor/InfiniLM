#include "gemma4_decoder_layer.hpp"

#include "../../execution/submit.hpp"
#include "../../models/models_registry.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

Gemma4DecoderLayer::Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                                       std::shared_ptr<config::ModelConfig> model_config,
                                       size_t layer_idx,
                                       const engine::distributed::RankInfo &rank_info,
                                       backends::AttentionBackend attention_backend,
                                       const layers::moe::EPConfig &ep_config)
    : layer_idx_(layer_idx) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        Gemma4TextConfig cfg(model_config);
        const auto dtype = model_config->get_dtype();
        const size_t hidden = cfg.hidden_size();
        const double eps = cfg.rms_norm_eps();

        input_layernorm_ = this->bind_child(
            "input_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
        post_attention_layernorm_ = this->bind_child(
            "post_attention_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
        pre_feedforward_layernorm_ = this->bind_child(
            "pre_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));
        post_feedforward_layernorm_ = this->bind_child(
            "post_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden, eps, dtype));

        self_attn_ = this->bind_child(
            "self_attn",
            std::make_shared<Gemma4Attention>(runtime, model_config, layer_idx,
                                              rank_info, attention_backend, ep_config));
        mlp_ = this->bind_child(
            "mlp",
            std::make_shared<Gemma4MLP>(runtime, model_config, layer_idx,
                                        rank_info, attention_backend, ep_config));

        // layer_scalar is a plain checkpoint buffer [1] (all ones in HF init).
        layer_scalar_ = this->bind_weight(
            "layer_scalar",
            infinilm::weights::Weight(runtime, {1}, dtype));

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

infinilm::runtime::Tensor Gemma4DecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = *forward_context.runtime;
    auto residual = hidden_states;
    auto h = input_layernorm_->forward(runtime, hidden_states);
    h = self_attn_->forward(positions, h, forward_context);
    h = post_attention_layernorm_->forward(runtime, h);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        residual, h, h);

    residual = h;
    h = pre_feedforward_layernorm_->forward(runtime, h);
    h = mlp_->forward(runtime, h);
    h = post_feedforward_layernorm_->forward(runtime, h);
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        residual, h, h);

    // h *= layer_scalar (broadcast [1] over all elements)
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        h, layer_scalar_.tensor(), h);
    return h;
}

} // namespace infinilm::models::gemma4_unified
