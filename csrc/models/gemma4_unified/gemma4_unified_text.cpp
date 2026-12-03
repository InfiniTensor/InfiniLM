#include "gemma4_unified_text.hpp"

#include "../../execution/submit.hpp"
#include "../../models/models_registry.hpp"
#include "runtime/runtime.hpp"

#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::models::gemma4_unified {
namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Tensor add_tensors(Runtime &runtime, const Tensor &left, const Tensor &right) {
    auto output = Tensor::empty(runtime, left->shape(), left->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), left,
        right, output);
    return output;
}

Tensor multiply_broadcast(Runtime &runtime, const Tensor &input,
                          const Tensor &other) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), input,
        other, output);
    return output;
}

void require_single_rank(const engine::distributed::RankInfo &rank_info) {
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument(
            "Gemma4Unified text currently supports tp=1, pp=1 only");
    }
}

} // namespace

Gemma4UnifiedMLP::Gemma4UnifiedMLP(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    (void)layer_idx;
    (void)attention_backend;
    (void)ep_config;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    require_single_rank(rank_info);
    const auto spec = parse_gemma4_unified_text_spec(*model_config);
    const size_t hidden = spec.hidden_size;
    const size_t intermediate = spec.intermediate_size;
    try {
        gate_proj_ = std::make_shared<infinilm::nn::Linear>(
            runtime, hidden, intermediate, false, spec.dtype);
        this->bind_child("gate_proj", gate_proj_);
        up_proj_ = std::make_shared<infinilm::nn::Linear>(
            runtime, hidden, intermediate, false, spec.dtype);
        this->bind_child("up_proj", up_proj_);
        down_proj_ = std::make_shared<infinilm::nn::Linear>(
            runtime, intermediate, hidden, false, spec.dtype);
        this->bind_child("down_proj", down_proj_);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

Tensor Gemma4UnifiedMLP::forward(
    Runtime &runtime, const Tensor &hidden_states) const {
    auto input = hidden_states;
    auto gate = gate_proj_->forward(runtime, input);
    auto up = up_proj_->forward(runtime, input);
    auto activated = Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()), gate,
        std::string("tanh"), activated);
    auto gated = Tensor::empty(runtime, activated->shape(), activated->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        activated, up, gated);
    return down_proj_->forward(runtime, gated);
}

Gemma4UnifiedTextDecoderLayer::Gemma4UnifiedTextDecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    require_single_rank(rank_info);
    const auto spec = parse_gemma4_unified_text_spec(*model_config);
    if (layer_idx >= spec.layers.size()) {
        throw std::out_of_range(
            "Gemma4UnifiedTextDecoderLayer layer index is out of range");
    }
    try {
        input_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec.hidden_size, spec.rms_norm_eps, spec.dtype);
        this->bind_child("input_layernorm", input_layernorm_);
        post_attention_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec.hidden_size, spec.rms_norm_eps, spec.dtype);
        this->bind_child("post_attention_layernorm", post_attention_layernorm_);
        pre_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec.hidden_size, spec.rms_norm_eps, spec.dtype);
        this->bind_child("pre_feedforward_layernorm",
                         pre_feedforward_layernorm_);
        post_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec.hidden_size, spec.rms_norm_eps, spec.dtype);
        this->bind_child("post_feedforward_layernorm",
                         post_feedforward_layernorm_);

        self_attn_ = std::make_shared<Gemma4UnifiedAttention>(
            runtime, model_config, layer_idx, rank_info, attention_backend,
            ep_config);
        this->bind_child("self_attn", self_attn_);
        mlp_ = std::make_shared<Gemma4UnifiedMLP>(
            runtime, model_config, layer_idx, rank_info, attention_backend,
            ep_config);
        this->bind_child("mlp", mlp_);

        layer_scalar_ = this->bind_weight(
            "layer_scalar",
            infinilm::weights::Weight(runtime, infinilm::runtime::Shape{1},
                                      spec.dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

Tensor Gemma4UnifiedTextDecoderLayer::forward(
    const Tensor &positions, const Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden = hidden_states;
    auto residual = hidden;
    hidden = input_layernorm_->forward(runtime, hidden);
    hidden = self_attn_->forward(positions, hidden, forward_context);
    hidden = post_attention_layernorm_->forward(runtime, hidden);
    hidden = add_tensors(runtime, hidden, residual);

    residual = hidden;
    hidden = pre_feedforward_layernorm_->forward(runtime, hidden);
    hidden = mlp_->forward(runtime, hidden);
    hidden = post_feedforward_layernorm_->forward(runtime, hidden);
    hidden = add_tensors(runtime, hidden, residual);
    hidden = multiply_broadcast(runtime, hidden, layer_scalar_);
    return hidden;
}

Gemma4UnifiedTextModel::Gemma4UnifiedTextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    require_single_rank(rank_info);
    const auto spec = parse_gemma4_unified_text_spec(*model_config);
    hidden_size_ = spec.hidden_size;
    dtype_ = spec.dtype;
    try {
        embed_tokens_ = std::make_shared<infinilm::layers::Embedding>(
            runtime, spec.vocab_size, spec.hidden_size, std::nullopt,
            spec.dtype);
        this->bind_child("embed_tokens", embed_tokens_);

        layers_.reserve(spec.layers.size());
        for (size_t i = 0; i < spec.layers.size(); ++i) {
            auto layer = std::make_shared<Gemma4UnifiedTextDecoderLayer>(
                runtime, model_config, i, rank_info, attention_backend,
                ep_config);
            this->bind_child("layers." + std::to_string(i), layer);
            layers_.push_back(std::move(layer));
        }
        norm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec.hidden_size, spec.rms_norm_eps, spec.dtype);
        this->bind_child("norm", norm_);

        embed_scale_ = Tensor::empty(runtime, {1}, spec.dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()),
            embed_scale_,
            std::sqrt(static_cast<double>(spec.hidden_size)), embed_scale_);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

Tensor Gemma4UnifiedTextModel::embed_tokens(
    const Tensor &input_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto embedded = embed_tokens_->forward(runtime, input_ids);
    return multiply_broadcast(runtime, embedded, embed_scale_);
}

Tensor Gemma4UnifiedTextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Gemma4Unified text requires input_ids");
    }
    if (!input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4Unified text requires position_ids");
    }
    auto hidden = embed_tokens(input.input_ids.value(), forward_context);
    return forward_embeddings(hidden, input.position_ids.value(),
                              forward_context);
}

Tensor Gemma4UnifiedTextModel::forward_embeddings(
    const Tensor &hidden_states,
    const Tensor &positions,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden = hidden_states;
    for (const auto &layer : layers_) {
        hidden = layer->forward(positions, hidden, forward_context);
    }
    return norm_->forward(runtime, hidden);
}

} // namespace infinilm::models::gemma4_unified
