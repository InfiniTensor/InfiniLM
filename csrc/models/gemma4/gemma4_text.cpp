#include "gemma4_text.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_ops.hpp"

#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {

Gemma4MLP::Gemma4MLP(infinilm::runtime::Runtime &runtime,
                     size_t hidden_size,
                     size_t intermediate_size,
                     const infinilm::runtime::DataType &dtype,
                     const engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("Gemma4 MLP construction requires eager Runtime");
    }
    try {
        auto register_fn = [this](const std::string &name, infinilm::weights::Weight param) {
            this->bind_weight(name, std::move(param));
        };
        auto no_quant = std::make_shared<infinilm::quantization::NoneQuantization>(nullptr);
        gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
            runtime, hidden_size, intermediate_size, "gate_proj", "up_proj",
            register_fn, no_quant, false, dtype, rank_info);
        down_proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, intermediate_size, hidden_size, false, dtype);
        this->bind_child("down_proj", down_proj_);
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4MLP::forward(infinilm::runtime::Runtime &runtime,
                                             const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    auto gate_up = gate_up_proj_->forward(runtime, x);
    auto activated = gemma4_gelu_tanh_and_mul(runtime, gate_up);
    return down_proj_->forward(runtime, activated);
}

Gemma4DecoderLayer::Gemma4DecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const Gemma4Spec &spec,
    const Gemma4LayerSpec &layer_spec,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config)
    : layer_idx_(layer_idx),
      use_ple_(spec.use_ple),
      use_moe_(spec.enable_moe),
      rms_norm_eps_(spec.rms_norm_eps) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    const auto dtype = model_config->get_dtype();
    const size_t hidden_size = spec.hidden_size;
    try {
        input_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, spec.rms_norm_eps, dtype);
        this->bind_child("input_layernorm", input_layernorm_);
        self_attn_ = std::make_shared<Gemma4Attention>(
            runtime, model_config, layer_idx, layer_spec, rank_info, attention_backend, ep_config);
        this->bind_child("self_attn", self_attn_);
        post_attention_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, spec.rms_norm_eps, dtype);
        this->bind_child("post_attention_layernorm", post_attention_layernorm_);
        pre_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, spec.rms_norm_eps, dtype);
        this->bind_child("pre_feedforward_layernorm", pre_feedforward_layernorm_);
        post_feedforward_layernorm_ = std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, spec.rms_norm_eps, dtype);
        this->bind_child("post_feedforward_layernorm", post_feedforward_layernorm_);
        mlp_ = std::make_shared<Gemma4MLP>(runtime, hidden_size, layer_spec.intermediate_size, dtype, rank_info);
        this->bind_child("mlp", mlp_);

        if (use_moe_) {
            router_ = this->bind_child(
                "router",
                std::make_shared<Gemma4Router>(
                    runtime, hidden_size, spec.num_experts, spec.top_k_experts,
                    spec.rms_norm_eps, dtype));
            experts_ = this->bind_child(
                "experts",
                std::make_shared<Gemma4Experts>(
                    runtime, hidden_size, spec.moe_intermediate_size,
                    spec.num_experts, dtype));
            post_feedforward_layernorm_1_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size, spec.rms_norm_eps, dtype);
            this->bind_child("post_feedforward_layernorm_1", post_feedforward_layernorm_1_);
            post_feedforward_layernorm_2_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size, spec.rms_norm_eps, dtype);
            this->bind_child("post_feedforward_layernorm_2", post_feedforward_layernorm_2_);
            pre_feedforward_layernorm_2_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size, spec.rms_norm_eps, dtype);
            this->bind_child("pre_feedforward_layernorm_2", pre_feedforward_layernorm_2_);
        }

        if (use_ple_) {
            per_layer_input_gate_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, hidden_size, spec.ple_dim, false, dtype);
            this->bind_child("per_layer_input_gate", per_layer_input_gate_);
            per_layer_projection_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, spec.ple_dim, hidden_size, false, dtype);
            this->bind_child("per_layer_projection", per_layer_projection_);
            post_per_layer_input_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, hidden_size, spec.rms_norm_eps, dtype);
            this->bind_child("post_per_layer_input_norm", post_per_layer_input_norm_);
        }
        layer_scalar_ = this->bind_weight(
            "layer_scalar", infinilm::weights::Weight(runtime, {1}, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4DecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &per_layer_input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto residual = hidden_states;
    auto normalized = input_layernorm_->forward(runtime, residual);
    auto attn = self_attn_->forward(positions, normalized, forward_context);
    attn = post_attention_layernorm_->forward(runtime, attn);
    // Fused: residual += attn; attn = pre_feedforward_layernorm(residual).
    pre_feedforward_layernorm_->forward_inplace(runtime, attn, residual);
    auto ffn = mlp_->forward(runtime, attn);
    if (use_moe_) {
        const auto shape = residual->shape();
        const size_t tokens = shape[0] * shape[1];
        const size_t hidden_dim = shape[2];
        auto flat_residual = residual->is_contiguous() ? residual : residual->contiguous(runtime);
        auto res_3d = flat_residual->view({tokens, 1, hidden_dim});
        // Fused dual RMSNorm #1: compute router input norm and pre_feedforward_layernorm_2
        // in a single FusedQkRmsNorm kernel launch (-30 ops/tok on 26B-A4B).
        auto [router_normed_3d, expert_in_3d] = gemma4_fused_qk_rms_norm(
            runtime, res_3d, res_3d,
            router_->norm_weight(), pre_feedforward_layernorm_2_->weight(),
            static_cast<float>(rms_norm_eps_));
        auto [topk_weights, topk_ids] = router_->forward_prenormed(
            runtime, router_normed_3d->view({tokens, hidden_dim}));
        auto expert_branch = experts_->forward(
            runtime, expert_in_3d->view({tokens, hidden_dim}), topk_weights, topk_ids);
        auto flat_ffn = ffn->is_contiguous() ? ffn : ffn->contiguous(runtime);
        // Fused dual RMSNorm #2: compute post_feedforward_layernorm_1 (dense) and
        // post_feedforward_layernorm_2 (expert) in a single FusedQkRmsNorm launch (-30 ops/tok).
        auto [dense_branch_3d, expert_branch_3d] = gemma4_fused_qk_rms_norm(
            runtime, flat_ffn->view({tokens, 1, hidden_dim}),
            expert_branch->view({tokens, 1, hidden_dim}),
            post_feedforward_layernorm_1_->weight(),
            post_feedforward_layernorm_2_->weight(),
            static_cast<float>(rms_norm_eps_));
        auto dense_branch = dense_branch_3d->view(shape);
        auto expert_normed = expert_branch_3d->view(shape);
        // Fused: expert_normed += dense_branch; dense_branch = post_feedforward_layernorm(expert_normed).
        post_feedforward_layernorm_->forward_inplace(runtime, dense_branch, expert_normed);
        ffn = dense_branch;
    } else {
        ffn = post_feedforward_layernorm_->forward(runtime, ffn);
    }

    if (use_ple_) {
        auto hidden = gemma4_add(runtime, residual, ffn);
        residual = hidden;
        auto gate = per_layer_input_gate_->forward(runtime, residual);
        auto gated = gemma4_gelu_tanh_and_mul(runtime, gate, per_layer_input);
        auto projected = per_layer_projection_->forward(runtime, gated);
        projected = post_per_layer_input_norm_->forward(runtime, projected);
        if (layer_scalar_folded_) {
            // post_per_layer_input_norm_ weight already includes layer_scalar_value_:
            // out = projected * layer_scalar + layer_scalar * residual.
            return gemma4_add_alpha(runtime, projected, residual, layer_scalar_value_);
        }
        hidden = gemma4_add(runtime, residual, projected);
        return gemma4_mul_scalar(runtime, hidden, layer_scalar_value_);
    }
    if (layer_scalar_folded_) {
        // post_feedforward_layernorm_ weight already includes layer_scalar_value_:
        // out = ffn * layer_scalar + layer_scalar * residual.
        return gemma4_add_alpha(runtime, ffn, residual, layer_scalar_value_);
    }
    auto hidden = gemma4_add(runtime, residual, ffn);
    return gemma4_mul_scalar(runtime, hidden, layer_scalar_value_);
}

void Gemma4DecoderLayer::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    if (!layer_scalar_loaded_) {
        auto bytes = download_contiguous(runtime, layer_scalar_);
        if (bytes.size() < 2) {
            throw std::runtime_error("Gemma4 layer_scalar is empty");
        }
        if (layer_scalar_->dtype() == infinilm::runtime::DataType::kBFloat16) {
            uint16_t bits = 0;
            std::memcpy(&bits, bytes.data(), sizeof(bits));
            layer_scalar_value_ = bf16_bits_to_float(bits);
        } else if (layer_scalar_->dtype() == infinilm::runtime::DataType::kFloat32) {
            float value = 0.0f;
            std::memcpy(&value, bytes.data(), sizeof(value));
            layer_scalar_value_ = static_cast<double>(value);
        } else {
            throw std::runtime_error("Gemma4 layer_scalar must be bf16 or fp32");
        }
        layer_scalar_loaded_ = true;
    }
    if (!layer_scalar_folded_) {
        // Fold layer_scalar into the final layer RMSNorm weight so the
        // layer epilogue `(residual + norm(x)) * layer_scalar` executes as a
        // single fused `Add(norm_scaled(x), residual, alpha=layer_scalar)` op
        // without a trailing MulScalar kernel launch.
        auto final_norm = use_ple_ ? post_per_layer_input_norm_ : post_feedforward_layernorm_;
        if (final_norm && final_norm->weight()) {
            auto w = final_norm->weight();
            auto scaled_w = gemma4_mul_scalar(runtime, w, layer_scalar_value_);
            w->copy_from(runtime, scaled_w);
            if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
                runtime.syncStream();
            }
            layer_scalar_folded_ = true;
        }
    }
    if (!use_moe_ || moe_scaled_) {
        return;
    }
    // Fold the per-expert router scale into the down projection so the fused
    // kernel only needs the normalized top-k weights.
    const size_t num_experts = router_->num_experts();
    auto down_proj = experts_->down_proj();
    auto scale = router_->per_expert_scale()->view({num_experts, 1, 1});
    auto scaled = gemma4_mul_tensor(runtime, down_proj, scale);
    down_proj->copy_from(runtime, scaled);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    moe_scaled_ = true;
}

Gemma4TextModel::Gemma4TextModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config)
    : spec_(parse_gemma4_spec(*model_config)),
      use_ple_(spec_.use_ple) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    const auto dtype = model_config->get_dtype();
    try {
        embed_tokens_ = std::make_shared<infinilm::layers::Embedding>(
            runtime, spec_.vocab_size, spec_.hidden_size, std::nullopt, dtype);
        this->bind_child("embed_tokens", embed_tokens_);
        embed_tokens_weight_ = embed_tokens_->weight();
        if (spec_.vision.present) {
            vision_tower_ = this->bind_child(
                "vision_tower",
                std::make_shared<Gemma4VisionTower>(runtime, spec_.vision, dtype));
            embed_vision_ = this->bind_child(
                "embed_vision",
                std::make_shared<Gemma4Embedder>(
                    runtime, spec_.vision.hidden_size, spec_.hidden_size,
                    spec_.vision.rms_norm_eps, dtype));
        }
        if (spec_.audio.present) {
            audio_tower_ = this->bind_child(
                "audio_tower",
                std::make_shared<Gemma4AudioTower>(runtime, spec_.audio, dtype));
            embed_audio_ = this->bind_child(
                "embed_audio",
                std::make_shared<Gemma4Embedder>(
                    runtime, spec_.audio.output_proj_dims, spec_.hidden_size,
                    spec_.audio.rms_norm_eps, dtype));
        }
        if (use_ple_) {
            const size_t ple_total = spec_.num_hidden_layers * spec_.ple_dim;
            embed_tokens_per_layer_ = std::make_shared<infinilm::layers::Embedding>(
                runtime, spec_.vocab_size_per_layer_input, ple_total, std::nullopt, dtype);
            this->bind_child("embed_tokens_per_layer", embed_tokens_per_layer_);
            per_layer_model_projection_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, spec_.hidden_size, ple_total, false, dtype);
            per_layer_model_projection_->set_alpha(
                static_cast<float>(1.0 / std::sqrt(static_cast<double>(spec_.hidden_size))));
            this->bind_child("per_layer_model_projection", per_layer_model_projection_);
            per_layer_projection_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec_.ple_dim, spec_.rms_norm_eps, dtype);
            this->bind_child("per_layer_projection_norm", per_layer_projection_norm_);
        }
        layers_.reserve(spec_.num_hidden_layers);
        for (size_t i = 0; i < spec_.num_hidden_layers; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4DecoderLayer>(
                    runtime, model_config, i, spec_, spec_.layers[i], rank_info, attention_backend, ep_config)));
        }
        for (size_t i = 0; i < layers_.size(); ++i) {
            const auto &layer_spec = spec_.layers[i];
            if (layer_spec.kv_shared) {
                auto *producer = const_cast<Gemma4Attention *>(layers_[layer_spec.kv_producer_layer]->attention_ptr());
                producer->set_has_kv_consumers(true);
                layers_[i]->set_kv_producer(producer);
            }
        }
        norm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec_.hidden_size, spec_.rms_norm_eps, dtype);
        this->bind_child("norm", norm_);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void Gemma4TextModel::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    if (use_ple_ && per_layer_projection_norm_ && !ple_norm_weight_scaled_) {
        ple_norm_weight_scaled_ = gemma4_persist_tensor(
            runtime, gemma4_mul_scalar(
                         runtime, per_layer_projection_norm_->weight(), std::sqrt(0.5)));
    }
}

infinilm::runtime::Tensor Gemma4TextModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4 text forward requires input_ids and position_ids");
    }
    auto input_ids = input.input_ids.value();
    struct MediaItem {
        size_t packed_start;
        size_t span;
        infinilm::runtime::Tensor pixels;
        infinilm::runtime::Tensor metadata;
    };
    std::vector<MediaItem> media_items;
    const bool has_media = input.pixel_values.has_value() && !input.pixel_values->empty();
    auto embedding_ids = input_ids;
    if (has_media) {
        if (!input.image_bound.has_value() || !input.image_grid_thw.has_value()) {
            throw std::invalid_argument("Gemma4 media input requires image_bound and metadata");
        }
        if (input.pixel_values->size() != input.image_bound->size()
            || input.pixel_values->size() != input.image_grid_thw->size()) {
            throw std::invalid_argument("Gemma4 media tensors, bounds and metadata count mismatch");
        }
        const auto &req_ids = input.image_req_ids.has_value()
                                ? input.image_req_ids.value()
                                : forward_context.mm_metadata.image_req_ids.value();
        if (req_ids.size() != input.pixel_values->size()) {
            throw std::invalid_argument("Gemma4 media request ids count mismatch");
        }
        auto ids_bytes = download_contiguous(runtime, input_ids);
        if (input_ids->dtype() != infinilm::runtime::DataType::kInt64) {
            throw std::invalid_argument("Gemma4 expects int64 input_ids");
        }
        std::vector<int64_t> ids_host(input_ids->numel());
        std::memcpy(ids_host.data(), ids_bytes.data(), ids_bytes.size());
        std::vector<int32_t> offsets;
        if (input.input_offsets.has_value()) {
            auto off_bytes = download_contiguous(runtime, input.input_offsets.value());
            offsets.resize(input.input_offsets.value()->numel());
            std::memcpy(offsets.data(), off_bytes.data(), off_bytes.size());
        } else {
            offsets = {0, static_cast<int32_t>(input_ids->numel())};
        }
        for (size_t i = 0; i < input.pixel_values->size(); ++i) {
            auto bound_bytes = download_contiguous(runtime, input.image_bound->at(i));
            if (bound_bytes.size() != 2 * sizeof(int64_t)) {
                throw std::invalid_argument("Gemma4 media bound must be int64 [2]");
            }
            int64_t bound_values[2];
            std::memcpy(bound_values, bound_bytes.data(), sizeof(bound_values));
            const size_t req_id = req_ids[i];
            if (req_id + 1 >= offsets.size() || bound_values[0] < 0 || bound_values[1] < bound_values[0]) {
                throw std::invalid_argument("Gemma4 invalid media bound/request mapping");
            }
            const size_t packed_start = static_cast<size_t>(offsets[req_id]) + static_cast<size_t>(bound_values[0]);
            const size_t packed_end = static_cast<size_t>(offsets[req_id]) + static_cast<size_t>(bound_values[1]);
            if (packed_end > ids_host.size() || packed_end < packed_start) {
                throw std::invalid_argument("Gemma4 media span is outside packed input");
            }
            for (size_t pos = packed_start; pos < packed_end; ++pos) {
                ids_host[pos] = static_cast<int64_t>(spec_.pad_token_id);
            }
            media_items.push_back({packed_start, packed_end - packed_start,
                                   input.pixel_values->at(i), input.image_grid_thw->at(i)});
        }
        embedding_ids = upload_i64(runtime, ids_host, input_ids->shape());
    }
    auto hidden = embed_tokens_->forward(runtime, embedding_ids);
    hidden = gemma4_mul_scalar(runtime, hidden, std::sqrt(static_cast<double>(spec_.hidden_size)));

    if (has_media) {
        if (!hidden->is_contiguous()) {
            throw std::runtime_error("Gemma4 hidden embeddings must be contiguous for media replacement");
        }
        auto hidden_2d = hidden->view({hidden->size(0) * hidden->size(1), hidden->size(2)});
        for (const auto &item : media_items) {
            infinilm::runtime::Tensor text_features;
            if (item.metadata->ndim() == 2) {
                if (!vision_tower_ || !embed_vision_) {
                    throw std::runtime_error("Gemma4 image input requires a vision tower");
                }
                auto vision_rows = vision_tower_->forward(runtime, item.pixels, item.metadata);
                text_features = embed_vision_->forward(runtime, vision_rows);
            } else if (item.metadata->ndim() == 1) {
                if (!audio_tower_ || !embed_audio_) {
                    throw std::runtime_error("Gemma4 audio input requires an audio tower");
                }
                auto audio_rows = audio_tower_->forward(runtime, item.pixels, item.metadata);
                text_features = embed_audio_->forward(runtime, audio_rows);
            } else {
                throw std::invalid_argument("Gemma4 unsupported media metadata rank");
            }
            if (text_features->size(0) != item.span || text_features->size(1) != spec_.hidden_size) {
                throw std::runtime_error("Gemma4 media features do not match placeholder span");
            }
            hidden_2d->narrow({{0, item.packed_start, item.span}})->copy_from(runtime, text_features);
        }
        // Release reusable staging blocks created by vision/audio towers before
        // the language layers allocate their prefill buffers.
    }

    infinilm::runtime::Tensor per_layer_inputs;
    const auto hidden_shape = hidden->shape();
    if (hidden_shape.size() != 3) {
        throw std::invalid_argument("Gemma4 expects [batch, seq, hidden] embeddings");
    }
    const size_t batch = hidden_shape[0];
    const size_t seq = hidden_shape[1];
    const size_t layers = spec_.num_hidden_layers;
    const size_t ple_dim = spec_.ple_dim;

    if (use_ple_) {
        auto token_ple = embed_tokens_per_layer_->forward(runtime, embedding_ids);
        const auto ple_shape = infinilm::runtime::Shape{batch, seq, layers, ple_dim};
        token_ple = token_ple->view(ple_shape);

        auto projection_input = hidden;
        // alpha = 1 / sqrt(hidden_size) is folded into per_layer_model_projection_.
        auto projection = per_layer_model_projection_->forward(runtime, projection_input);
        projection = projection->view(ple_shape);
        if (ple_norm_weight_scaled_) {
            // ple_norm_weight_scaled_ = norm_weight * sqrt(0.5); fuse token_ple scale + 0.5^0.5 into Add alpha.
            projection = gemma4_rms_norm_raw(
                runtime, projection, ple_norm_weight_scaled_,
                static_cast<float>(spec_.rms_norm_eps));
            per_layer_inputs = gemma4_add_alpha(
                runtime, projection, token_ple,
                std::sqrt(static_cast<double>(ple_dim) * 0.5));
        } else {
            token_ple = gemma4_mul_scalar(runtime, token_ple, std::sqrt(static_cast<double>(ple_dim)));
            projection = gemma4_rms_norm_raw(
                runtime, projection, per_layer_projection_norm_->weight(),
                static_cast<float>(spec_.rms_norm_eps));
            per_layer_inputs = gemma4_add(runtime, projection, token_ple);
            per_layer_inputs = gemma4_mul_scalar(runtime, per_layer_inputs, std::sqrt(0.5));
        }
    }

    for (size_t i = 0; i < layers; ++i) {
        infinilm::runtime::Tensor per_layer;
        if (use_ple_) {
            per_layer = per_layer_inputs->narrow({{2, i, 1}})->squeeze(2);
        }
        hidden = layers_[i]->forward(input.position_ids.value(), hidden, per_layer, forward_context);
    }
    return norm_->forward(runtime, hidden);
}

} // namespace infinilm::models::gemma4
