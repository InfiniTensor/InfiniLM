#include "gemma4_unified_for_conditional_generation.hpp"

#include "../../cache/kv_cache.hpp"
#include "../../execution/submit.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"

#include <exception>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

void require_single_rank(const engine::distributed::RankInfo &rank_info) {
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument(
            "Gemma4Unified currently supports tp=1, pp=1 only");
    }
}

} // namespace

Gemma4UnifiedModel::Gemma4UnifiedModel(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    require_single_rank(rank_info);
    try {
        language_model_ = std::make_shared<Gemma4UnifiedTextModel>(
            runtime, model_config, rank_info, attention_backend, ep_config);
        this->bind_child("language_model", language_model_);
        const auto spec = parse_gemma4_unified_text_spec(*model_config);
        if (spec.vision.has_value()) {
            vision_embedder_ = std::make_shared<Gemma4UnifiedVisionEmbedder>(
                runtime, model_config);
            this->bind_child("vision_embedder", vision_embedder_);
            image_projection_ = std::make_shared<Gemma4UnifiedImageProjection>(
                runtime, model_config);
            this->bind_child("embed_vision", image_projection_);
        }
        if (spec.audio.has_value()) {
            audio_projection_ = std::make_shared<Gemma4UnifiedAudioProjection>(
                runtime, model_config);
            this->bind_child("embed_audio", audio_projection_);
        }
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

infinilm::runtime::Tensor Gemma4UnifiedModel::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    const bool has_images = input.pixel_values.has_value() && !input.pixel_values->empty();
    const bool has_audio = input.input_features.has_value() && !input.input_features->empty();
    if (!has_images && !has_audio) {
        return language_model_->forward(input, forward_context);
    }
    if (has_images && (!vision_embedder_ || !image_projection_)) {
        throw std::runtime_error(
            "Gemma4 image input requires a checkpoint with vision_config");
    }
    if (has_audio && !audio_projection_) {
        throw std::runtime_error(
            "Gemma4 audio input requires a checkpoint with audio_config");
    }
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument(
            "Gemma4 media input requires input_ids and position_ids");
    }

    const std::vector<size_t> *visual_ranges = nullptr;
    if (has_images) {
        if (!input.tgt_sizes.has_value()
            || input.tgt_sizes->size() != input.pixel_values->size()) {
            throw std::invalid_argument(
                "Gemma4 image input requires one tgt_sizes entry per image");
        }
        const auto &ranges = forward_context.mm_metadata.visual_token_ranges;
        if (!ranges.has_value() || ranges->empty()
            || ranges->size() != 2 * input.pixel_values->size()) {
            throw std::invalid_argument(
                "Gemma4 image input requires one visual token range per image");
        }
        visual_ranges = &ranges.value();
    }
    const std::vector<size_t> *audio_ranges = nullptr;
    if (has_audio) {
        if (!input.audio_token_ranges.has_value()
            || input.audio_token_ranges->empty()
            || input.audio_token_ranges->size()
                   != 2 * input.input_features->size()) {
            throw std::invalid_argument(
                "Gemma4 audio input requires one audio token range per audio");
        }
        audio_ranges = &input.audio_token_ranges.value();
    }

    auto &runtime = forward_context.require_runtime();
    auto hidden = language_model_->embed_tokens(*input.input_ids,
                                                forward_context);
    if (hidden->ndim() != 3 || hidden->size(0) != 1) {
        throw std::invalid_argument(
            "Gemma4 media input currently supports batch size 1");
    }
    if (has_images) {
        for (size_t image_idx = 0; image_idx < input.pixel_values->size();
             ++image_idx) {
            const auto &pixels = input.pixel_values->at(image_idx);
            const auto &positions = input.tgt_sizes->at(image_idx);
            auto features = vision_embedder_->forward(runtime, pixels, positions);
            features = image_projection_->forward(runtime, features);
            const size_t start = visual_ranges->at(2 * image_idx);
            const size_t end = visual_ranges->at(2 * image_idx + 1);
            if (end < start || end > hidden->size(1)) {
                throw std::invalid_argument(
                    "Gemma4 visual token range is outside the text sequence");
            }
            const size_t length = end - start;
            if (length != features->size(0)) {
                throw std::invalid_argument(
                    "Gemma4 image features do not match the visual token range");
            }
            auto destination = hidden->narrow({{1, start, length}});
            auto source = features->view({1, length, features->size(1)});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Copy::DefaultConfig(runtime.device().type()),
                source, false, destination);
        }
    }
    if (has_audio) {
        for (size_t audio_idx = 0; audio_idx < input.input_features->size();
             ++audio_idx) {
            const auto &features = input.input_features->at(audio_idx);
            auto projected = audio_projection_->forward(runtime, features);
            const size_t start = audio_ranges->at(2 * audio_idx);
            const size_t end = audio_ranges->at(2 * audio_idx + 1);
            if (end < start || end > hidden->size(1)) {
                throw std::invalid_argument(
                    "Gemma4 audio token range is outside the text sequence");
            }
            const size_t length = end - start;
            if (length != projected->size(0)) {
                throw std::invalid_argument(
                    "Gemma4 audio features do not match the audio token range");
            }
            auto destination = hidden->narrow({{1, start, length}});
            auto source = projected->view({1, length, projected->size(1)});
            infinilm::execution::submit<infini::ops::Copy>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Copy::DefaultConfig(runtime.device().type()),
                source, false, destination);
        }
    }
    return language_model_->forward_embeddings(
        hidden, *input.position_ids, forward_context);
}

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    require_single_rank(rank_info);
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "Gemma4Unified currently supports the static attention cache only");
    }
    model_config_ = model_config;
    spec_ = parse_gemma4_unified_text_spec(*model_config);
    final_logit_softcapping_ = spec_.final_logit_softcapping;

    try {
        model_ = std::make_shared<Gemma4UnifiedModel>(
            runtime, model_config, rank_info, attention_backend, ep_config);
        this->bind_child("model", model_);

        lm_head_ = std::make_shared<infinilm::nn::Linear>(
            runtime, spec_.hidden_size, spec_.vocab_size, false, spec_.dtype);
        this->bind_child("lm_head", lm_head_);

        int32_t shift_value = -1;
        auto host_device = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
        auto shift_host = infinilm::runtime::Tensor::from_blob(
            &shift_value, {1}, infinilm::runtime::DataType::kInt32,
            host_device);
        last_token_shift_ = infinilm::runtime::Tensor::empty(
            runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);

        if (final_logit_softcapping_.has_value()) {
            softcap_mul_in_ = infinilm::runtime::Tensor::empty(
                runtime, {1}, spec_.dtype);
            softcap_mul_out_ = infinilm::runtime::Tensor::empty(
                runtime, {1}, spec_.dtype);
            softcap_add_ = infinilm::runtime::Tensor::empty(runtime, {1}, spec_.dtype);
            const auto config = infini::ops::Fill::DefaultConfig(
                runtime.device().type());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, config, softcap_mul_in_, 1.0 / 15.0, softcap_mul_in_);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, config, softcap_mul_out_, 60.0, softcap_mul_out_);
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, config, softcap_add_, -30.0, softcap_add_);
        }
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

infinilm::InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto hidden_states = model_->forward(input, forward_context);

    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3 && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow(
                {{0, 1, num_requests}});
            auto last_token_positions = infinilm::runtime::Tensor::empty(
                runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                end_offsets, last_token_shift_, last_token_positions);
            auto packed_hidden = hidden_states->view(
                {hidden_states->size(1), hidden_states->size(2)});
            auto gathered_hidden = infinilm::runtime::Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)},
                packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime,
                infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                last_token_positions, packed_hidden, gathered_hidden);
            lm_head_input = gathered_hidden->view(
                {1, num_requests, hidden_states->size(2)});
        }
    }

    auto logits = lm_head_->forward(runtime, lm_head_input);
    if (final_logit_softcapping_.has_value()) {
        // 30 * tanh(x / 30) == 60 * sigmoid(x / 15) - 30. The shared provider
        // set has Sigmoid but no Tanh; the algebraic form keeps the same
        // soft-cap shape while reusing existing operators.
        auto scaled = infinilm::runtime::Tensor::empty(
            runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            logits, softcap_mul_in_, scaled);
        auto sigmoid = infinilm::runtime::Tensor::empty(
            runtime, scaled->shape(), scaled->dtype());
        infinilm::execution::submit<infini::ops::Sigmoid>(
            runtime,
            infini::ops::Sigmoid::DefaultConfig(runtime.device().type()),
            scaled, sigmoid);
        auto amplified = infinilm::runtime::Tensor::empty(
            runtime, sigmoid->shape(), sigmoid->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            sigmoid, softcap_mul_out_, amplified);
        auto shifted = infinilm::runtime::Tensor::empty(
            runtime, amplified->shape(), amplified->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            amplified, softcap_add_, shifted);
        logits = shifted;
    }
    return {logits, hidden_states};
}

void Gemma4UnifiedForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    ::infinilm::backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        cache_config_.reset();
        forward_context.kv_cache_vec.clear();
        return;
    }
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "Gemma4Unified currently supports the static attention cache only");
    }
    const auto *static_config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    if (static_config == nullptr) {
        throw std::runtime_error(
            "Gemma4Unified requires a StaticKVCacheConfig");
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank_info);
    cache_config_ = cache_config->unique_copy();
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec.assign(spec_.layers.size(), infinilm::runtime::Tensor{});
    for (size_t i = 0; i < spec_.layers.size(); ++i) {
        const auto &layer = spec_.layers.at(i);
        kv_cache_vec[i] = cache::StaticKVCache::create_layer_kv_cache(
            runtime, rank_info, layer.head_dim, layer.head_dim,
            layer.num_key_value_heads, layer.num_key_value_heads,
            spec_.max_position_embeddings, model_config_->get_kv_cache_dtype(),
            *static_config);
    }
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
}

} // namespace infinilm::models::gemma4_unified

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);
} // namespace
