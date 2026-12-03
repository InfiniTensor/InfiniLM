#include "gemma4_unified_text.hpp"
#include "../../execution/submit.hpp"
#include "../../models/models_registry.hpp"
#include "runtime/runtime.hpp"

#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4UnifiedDecoderLayer::Gemma4UnifiedDecoderLayer(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const LayerGeometry &geometry) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    runtime.assertOwnerThread();
    const auto dtype = model_config->get_dtype();
    const size_t hidden = model_config->get<size_t>("hidden_size");
    const size_t intermediate = model_config->get<size_t>("intermediate_size");
    const double eps = model_config->get<double>("rms_norm_eps");

    try {
        input_layernorm_ = this->bind_child("input_layernorm", std::make_shared<Gemma4RMSNorm>(
                                                                   runtime, hidden, eps, dtype, true));
        post_attention_layernorm_ = this->bind_child("post_attention_layernorm", std::make_shared<Gemma4RMSNorm>(
                                                                                     runtime, hidden, eps, dtype, true));
        pre_feedforward_layernorm_ = this->bind_child("pre_feedforward_layernorm", std::make_shared<Gemma4RMSNorm>(
                                                                                       runtime, hidden, eps, dtype, true));
        post_feedforward_layernorm_ = this->bind_child("post_feedforward_layernorm", std::make_shared<Gemma4RMSNorm>(
                                                                                         runtime, hidden, eps, dtype, true));
        self_attn_ = this->bind_child("self_attn", std::make_shared<Gemma4UnifiedAttention>(
                                                       runtime, model_config, layer_idx, rank_info, attention_backend, geometry));

        gate_proj_ = this->bind_child("mlp.gate_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                                                           runtime, hidden, intermediate, false, dtype));
        up_proj_ = this->bind_child("mlp.up_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                                                       runtime, hidden, intermediate, false, dtype));
        down_proj_ = this->bind_child("mlp.down_proj", std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                                                           runtime, intermediate, hidden, false, dtype));

        layer_scalar_ = this->bind_weight(
            "layer_scalar", infinilm::weights::Weight(runtime, {1}, dtype));
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            layer_scalar_.tensor(), 1.0, layer_scalar_.tensor());

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

Tensor Gemma4UnifiedDecoderLayer::forward(const Tensor &positions,
                                          const Tensor &hidden_states,
                                          infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();

    // Gemma 4 uses a norm-then-residual pattern rather than the fused
    // add-and-norm pattern of Llama-style models.
    auto residual = hidden_states;
    auto h = input_layernorm_->forward(runtime, residual);
    h = self_attn_->forward(positions, h, forward_context);
    h = post_attention_layernorm_->forward(runtime, h);

    auto attn_residual = Tensor::empty(runtime, h->shape(), h->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        h, residual, attn_residual);
    INFINILM_TRACE_OP(Add, attn_residual);

    residual = attn_residual;
    h = pre_feedforward_layernorm_->forward(runtime, residual);

    auto gate = gate_proj_->forward(runtime, h);
    auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        gate, std::string{"tanh"}, activated);
    INFINILM_TRACE_OP(Gelu, activated);
    auto up = up_proj_->forward(runtime, h);
    auto fused = Tensor::empty(runtime, activated->shape(), activated->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        activated, up, fused);
    INFINILM_TRACE_OP(Mul, fused);
    h = down_proj_->forward(runtime, fused);
    h = post_feedforward_layernorm_->forward(runtime, h);

    auto ffn_residual = Tensor::empty(runtime, h->shape(), h->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        h, residual, ffn_residual);
    INFINILM_TRACE_OP(Add, ffn_residual);

    auto scaled = Tensor::empty(runtime, ffn_residual->shape(), ffn_residual->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        ffn_residual, layer_scalar_.tensor(), scaled);
    INFINILM_TRACE_OP(Mul, scaled);
    return scaled;
}

Gemma4UnifiedTextModel::Gemma4UnifiedTextModel(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    runtime.assertOwnerThread();
    if (rank_info.pp_size != 1 || rank_info.tp_size != 1) {
        throw std::invalid_argument("Gemma4Unified requires PP=1 and TP=1 in this milestone");
    }
    const auto dtype = model_config->get_dtype();
    hidden_size_ = model_config->get<size_t>("hidden_size");

    try {
        const auto vocab = model_config->get<size_t>("vocab_size");
        const auto padding = model_config->get_or<int64_t>("pad_token_id", 0);
        embed_tokens_ = this->bind_child("embed_tokens", std::make_shared<infinilm::layers::Embedding>(
                                                             runtime, vocab, hidden_size_, padding, dtype));

        embed_scale_ = Tensor::empty(runtime, {1}, dtype);
        const double scale = std::sqrt(static_cast<double>(hidden_size_));
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            embed_scale_, scale, embed_scale_);

        const auto geometries = layer_geometries(model_config);
        const size_t num_layers = model_config->get<size_t>("num_hidden_layers");
        if (geometries.size() != num_layers) {
            throw std::invalid_argument("Gemma4Unified layer geometry count mismatch");
        }
        layers_.reserve(num_layers);
        for (size_t i = 0; i < num_layers; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4UnifiedDecoderLayer>(
                    runtime, model_config, i, rank_info, attention_backend, geometries[i])));
        }
        norm_ = this->bind_child("norm", std::make_shared<Gemma4RMSNorm>(
                                             runtime, hidden_size_, model_config->get<double>("rms_norm_eps"), dtype, true));

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

Tensor Gemma4UnifiedTextModel::embed_tokens(const Tensor &input_ids,
                                            infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto token_ids = input_ids;
    auto embedded = embed_tokens_->forward(runtime, token_ids);
    auto scaled = Tensor::empty(runtime, embedded->shape(), embedded->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        embedded, embed_scale_, scaled);
    INFINILM_TRACE_OP(Mul, scaled);
    return scaled;
}

Tensor Gemma4UnifiedTextModel::forward(const infinilm::InfinilmModel::Input &input,
                                       infinilm::global_state::ForwardContext &forward_context) const {
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4Unified text forward requires input_ids and position_ids");
    }
    auto hidden = embed_tokens(*input.input_ids, forward_context);
    return forward_embeds(hidden, *input.position_ids, forward_context);
}

Tensor Gemma4UnifiedTextModel::forward_embeds(const Tensor &inputs_embeds,
                                              const Tensor &position_ids,
                                              infinilm::global_state::ForwardContext &forward_context) const {
    auto hidden = inputs_embeds;
    for (const auto &layer : layers_) {
        hidden = layer->forward(position_ids, hidden, forward_context);
    }
    return norm_->forward(forward_context.require_runtime(), hidden);
}

} // namespace infinilm::models::gemma4_unified
