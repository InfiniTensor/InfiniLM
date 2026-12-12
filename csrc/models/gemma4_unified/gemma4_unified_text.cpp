#include "gemma4_unified_text.hpp"

#include <cmath>
#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../models/models_registry.hpp"
#include "../../parallel/topology.hpp"
#include "gemma4_unified_decoder_layer.hpp"
#include "gemma4_unified_rope.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

} // namespace

Gemma4TextModel::Gemma4TextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        const auto &dtype{model_config->get_dtype()};
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t vocab_size = model_config->get<size_t>("vocab_size");
        num_hidden_layers_ = model_config->get<size_t>("num_hidden_layers");
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
        pp_size_ = rank.pp_size;

        // Target-model shape checks (verified on tiny/12B; other variants
        // fail explicitly instead of silently mismatching).
        if (model_config->get_or<size_t>("num_kv_shared_layers", 0) != 0) {
            throw std::invalid_argument(
                "gemma4_unified kv-shared layers (num_kv_shared_layers > 0) are not supported");
        }
        if (model_config->get_or<bool>("use_double_wide_mlp", false)) {
            throw std::invalid_argument("gemma4_unified use_double_wide_mlp=true is not supported");
        }
        const std::string hidden_activation = model_config->get_or<std::string>("hidden_activation", "gelu_pytorch_tanh");
        if (hidden_activation != "gelu_pytorch_tanh") {
            throw std::invalid_argument(
                "gemma4_unified hidden_activation must be gelu_pytorch_tanh, got " + hidden_activation);
        }
        const std::string bidirectional = model_config->get_or<std::string>("use_bidirectional_attention", "vision");
        if (bidirectional != "vision") {
            throw std::invalid_argument(
                "gemma4_unified use_bidirectional_attention must be \"vision\", got " + bidirectional);
        }

        // HF: EmbeddedScaledWordEmbedding with embed_scale = sqrt(hidden)
        // (rounded to the weight dtype before the multiply).
        embed_scale_ = std::sqrt(static_cast<double>(hidden_size_));

        // Dual-variant RoPE parameters (HF v5.10.0 serialization:
        // rope_parameters.{sliding_attention, full_attention}).
        const auto &json = model_config->get_config_json();
        nlohmann::json sliding_entry;
        nlohmann::json full_entry;
        if (json.contains("rope_parameters") && json["rope_parameters"].is_object()) {
            const auto &rp = json["rope_parameters"];
            if (rp.contains("sliding_attention") && rp["sliding_attention"].is_object()) {
                sliding_entry = rp["sliding_attention"];
            }
            if (rp.contains("full_attention") && rp["full_attention"].is_object()) {
                full_entry = rp["full_attention"];
            }
        }
        double theta_sliding = 10000.0;
        if (sliding_entry.contains("rope_theta") && !sliding_entry["rope_theta"].is_null()) {
            theta_sliding = sliding_entry["rope_theta"].get<double>();
        }
        double theta_full = 1000000.0;
        double partial_rotary_factor = 0.25;
        if (full_entry.contains("rope_theta") && !full_entry["rope_theta"].is_null()) {
            theta_full = full_entry["rope_theta"].get<double>();
        }
        if (full_entry.contains("partial_rotary_factor") && !full_entry["partial_rotary_factor"].is_null()) {
            partial_rotary_factor = full_entry["partial_rotary_factor"].get<double>();
        }
        // Layer type and rope_type must match (unknown types fail explicitly
        // to avoid silent mismatches).
        if (sliding_entry.contains("rope_type") && !sliding_entry["rope_type"].is_null()
            && sliding_entry["rope_type"].get<std::string>() != "default") {
            throw std::invalid_argument(
                "gemma4_unified sliding_attention requires rope_type=default, got "
                + sliding_entry["rope_type"].get<std::string>());
        }
        if (full_entry.contains("rope_type") && !full_entry["rope_type"].is_null()
            && full_entry["rope_type"].get<std::string>() != "proportional") {
            throw std::invalid_argument(
                "gemma4_unified full_attention requires rope_type=proportional, got "
                + full_entry["rope_type"].get<std::string>());
        }

        const size_t head_dim = model_config->get<size_t>("head_dim");
        const size_t global_head_dim = model_config->get_or<size_t>("global_head_dim", head_dim);
        const size_t max_pos = model_config->get<size_t>("max_position_embeddings");
        if (!(theta_sliding > 0.0) || !(theta_full > 0.0)
            || !(partial_rotary_factor > 0.0 && partial_rotary_factor <= 1.0)) {
            throw std::invalid_argument("gemma4_unified rope parameters are invalid");
        }

        // Sliding layers: standard RoPE (theta=1e4, full width; GPT_NEOX
        // pairing consistent with the other framework models).
        sliding_rope_ = std::make_shared<infinilm::layers::RoPE>(
            runtime, head_dim, head_dim, max_pos, theta_sliding,
            infinilm::layers::RoPE::Algo::GPT_NEOX, dtype, runtime.device());
        // Global layers: proportional RoPE (theta=1e6, partial=0.25,
        // table-driven).
        const size_t rope_angles = static_cast<size_t>(partial_rotary_factor * static_cast<double>(global_head_dim)) / 2;
        global_rope_ = std::make_shared<ProportionalRoPE>(
            runtime, global_head_dim, max_pos, theta_full, rope_angles, dtype);

        // PP sharding: the layer range is split proportionally (same as the
        // framework TextModel).
        const auto [local_layer_begin, local_layer_end] = parallel::Topology(static_cast<size_t>(rank.tp_size), rank.pp_size, rank.pp_stage)
                                                              .layer_range(num_hidden_layers_);

        if (rank.pp_stage == 0) {
            embed_tokens_ = this->bind_child(
                "embed_tokens",
                std::make_shared<infinilm::layers::Embedding>(
                    runtime, vocab_size, hidden_size_, std::nullopt, dtype));
        }

        layers_.reserve(local_layer_end - local_layer_begin);
        for (size_t i = local_layer_begin; i < local_layer_end; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4DecoderLayer>(
                    runtime, model_config, i, rank, attention_backend, ep_config,
                    sliding_rope_, global_rope_)));
        }

        if (rank.pp_stage + 1 == rank.pp_size) {
            norm_ = this->bind_child(
                "norm",
                std::make_shared<infinilm::layers::RMSNorm>(
                    runtime, hidden_size_, rms_norm_eps, dtype));
        }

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

infinilm::runtime::Tensor Gemma4TextModel::embed_scaled(
    const infinilm::runtime::Tensor &input_ids,
    infinilm::runtime::Runtime &runtime) const {
    if (!embed_tokens_) {
        throw std::runtime_error(
            "gemma4_unified text embedding requires embed_tokens (PP stage 0 / PP=1)");
    }
    auto embeds = embed_tokens_->forward(runtime, input_ids);
    // x sqrt(hidden): the constant scale tensor is cached per shape (P1-C).
    // Decode shapes are fixed, so Fill runs once; Fill(double) rounds to the
    // dtype exactly like HF embed_scale.to(dtype), and reusing the constant
    // tensor is bit-identical to filling every time.
    if (!embed_scale_tensor_ || embed_scale_tensor_->shape() != embeds->shape()
        || embed_scale_tensor_->dtype() != embeds->dtype()) {
        embed_scale_tensor_ = infinilm::runtime::Tensor::empty(runtime, embeds->shape(), embeds->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            embed_scale_tensor_, embed_scale_, embed_scale_tensor_);
    }
    auto hidden = infinilm::runtime::Tensor::empty(runtime, embeds->shape(), embeds->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        embeds, embed_scale_tensor_, hidden);
    INFINILM_TRACE_OP(Mul, hidden);
    return hidden;
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto input_ids = input.input_ids.value();
    auto embeds = embed_scaled(input_ids, runtime);
    return forward_embeds(embeds, input.position_ids.value(), forward_context);
}

infinilm::runtime::Tensor Gemma4TextModel::forward_embeds(
    const infinilm::runtime::Tensor &inputs_embeds,
    const infinilm::runtime::Tensor &position_ids,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (pp_size_ > 1) {
        throw std::runtime_error(
            "gemma4_unified text forward currently supports PP=1 only "
            "(pipeline hardening is tracked in the design doc DR-9)");
    }

    // Note: inputs_embeds must already include the sqrt(hidden) scale (the
    // semantics after embed_scaled or HF masked_scatter).
    // B2.8 (pre-registered 2026-12-11): cross-layer chaining - each layer tail
    // fuses four ops (post_ff_ln -> add -> x layer_scalar -> next input_ln)
    // and the next layer consumes the normalized input directly; the last
    // layer absorbs the final norm. Launch accounting: per layer, from
    // `input_ln + RmsNormAddScale` (2 launches) to one fused tail launch.
    auto hidden = inputs_embeds;
    if (layers_.empty()) {
        return norm_->forward(runtime, hidden);
    }
    const auto first_next_weight = layers_.size() > 1 ? layers_[1]->input_norm_weight() : norm_->weight();
    auto chained = layers_.front()->forward_first(
        position_ids, hidden, first_next_weight, forward_context);
    hidden = chained.first;
    auto normed = chained.second;
    for (size_t i = 1; i < layers_.size(); ++i) {
        const auto next_weight = (i + 1 < layers_.size())
                                   ? layers_[i + 1]->input_norm_weight()
                                   : norm_->weight();
        auto step = layers_[i]->forward_chained(
            position_ids, normed, hidden, next_weight, forward_context);
        hidden = step.first;
        normed = step.second;
    }
    return normed;
}

} // namespace infinilm::models::gemma4_unified
