#include "gemma4_unified_for_conditional_generation.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../models_registry.hpp"
#include "gemma4_unified_linear.hpp"

#include <base/add.h>
#include <base/div.h>
#include <base/embedding.h>
#include <base/tanh.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

namespace {

template <typename T>
std::vector<T> copy_cpu_metadata(const infinilm::runtime::Tensor &tensor,
                                 infinilm::runtime::DataType dtype,
                                 infinilm::runtime::Runtime &runtime,
                                 const char *name) {
    if (!tensor || tensor->dtype() != dtype || !tensor->is_contiguous()) {
        throw std::invalid_argument(std::string("Gemma4Unified: ") + name + " has invalid dtype or layout");
    }
    std::vector<T> values(tensor->numel());
    if (values.empty()) {
        return values;
    }
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    if (tensor->device() == cpu) {
        std::memcpy(values.data(), tensor->data(), tensor->nbytes());
    } else if (tensor->device() == runtime.device()) {
        runtime.memcpyD2H(values.data(), tensor->data(), tensor->nbytes());
    } else {
        throw std::invalid_argument(std::string("Gemma4Unified: ") + name
                                    + " is on a different device from the explicit Runtime");
    }
    return values;
}

std::vector<infinilm::runtime::Tensor> allocate_kv_cache(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank,
    const cache::CacheConfig *cache_config,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    backends::AttentionBackend attention_backend) {
    cache::validate_cache_runtime(runtime, rank);
    const size_t num_layers = model_config->get<size_t>("num_hidden_layers");
    const size_t max_positions = model_config->get<size_t>("max_position_embeddings");
    const auto dtype = model_config->get_kv_cache_dtype();
    const auto geometries = layer_geometries(model_config);
    if (geometries.size() != num_layers) {
        throw std::invalid_argument("Gemma4Unified layer geometry count mismatch in cache allocation");
    }
    std::vector<infinilm::runtime::Tensor> kv_cache_vec(num_layers);

    if (attention_backend == backends::AttentionBackend::STATIC_ATTN) {
        const auto *config = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
        if (config == nullptr) {
            throw std::invalid_argument("Gemma4Unified requires StaticKVCacheConfig");
        }
        for (size_t i = 0; i < num_layers; ++i) {
            kv_cache_vec[i] = cache::StaticKVCache::create_layer_kv_cache(
                runtime, rank,
                geometries[i].head_dim, geometries[i].head_dim,
                geometries[i].num_key_value_heads, geometries[i].num_key_value_heads,
                max_positions, dtype, *config);
        }
    } else if (attention_backend == backends::AttentionBackend::PAGED_ATTN
               || attention_backend == backends::AttentionBackend::FLASH_ATTN) {
        const auto *config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
        if (config == nullptr) {
            throw std::invalid_argument("Gemma4Unified requires PagedKVCacheConfig");
        }
        for (size_t i = 0; i < num_layers; ++i) {
            kv_cache_vec[i] = cache::PagedKVCache::create_layer_kv_cache(
                runtime, rank,
                geometries[i].head_dim, geometries[i].head_dim,
                geometries[i].num_key_value_heads, geometries[i].num_key_value_heads,
                dtype, *config);
        }
    } else {
        throw std::runtime_error("Gemma4Unified unsupported attention backend");
    }
    runtime.syncStream();
    return kv_cache_vec;
}

std::pair<size_t, size_t> read_bound(const infinilm::runtime::Tensor &bound,
                                     infinilm::runtime::Runtime &runtime,
                                     size_t token_count) {
    const auto values = copy_cpu_metadata<int64_t>(
        bound, infinilm::runtime::DataType::kInt64, runtime, "media bound");
    if (values.size() < 2) {
        throw std::invalid_argument("Gemma4Unified media bound must contain [start, end)");
    }
    const auto start = static_cast<size_t>(values[0]);
    const auto end = static_cast<size_t>(values[1]);
    if (start > end || end > token_count) {
        throw std::invalid_argument("Gemma4Unified media bound is outside the sequence");
    }
    return {start, end};
}

} // namespace

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const infinilm::layers::moe::EPConfig &ep) {
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        model_config_ = model_config;
        const auto &json = model_config->get_config_json();
        const auto dtype = model_config->get_dtype();
        const size_t hidden = model_config->get<size_t>("hidden_size");
        const size_t vocab = model_config->get<size_t>("vocab_size");
        has_vision_ = json.contains("vision_config") && json.at("vision_config").is_object();
        has_audio_ = json.contains("audio_config") && json.at("audio_config").is_object();
        softcap_ = json.value("final_logit_softcapping", 0.0);

        language_model_ = this->bind_child(
            "language_model", std::make_shared<Gemma4UnifiedTextModel>(
                                  runtime, model_config, rank, attention_backend));
        lm_head_ = this->bind_child(
            "lm_head", make_gemma4_linear(
                           runtime, hidden, vocab, false, dtype));
        int32_t shift_value = -1;
        infinilm::runtime::Tensor shift_host = infinilm::runtime::Tensor::from_blob(
            &shift_value, {1}, infinilm::runtime::DataType::kInt32,
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = infinilm::runtime::Tensor::empty(
            runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);
        if (has_vision_) {
            vision_embedder_ = this->bind_child(
                "vision_embedder", std::make_shared<Gemma4UnifiedImageProjection>(
                                       runtime, model_config, dtype));
        }
        if (has_audio_) {
            embed_audio_ = this->bind_child(
                "embed_audio", std::make_shared<Gemma4UnifiedAudioProjection>(
                                   runtime, model_config, dtype));
        }
        (void)ep;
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

void Gemma4UnifiedForConditionalGeneration::replace_multimodal_embeds(
    const Input &input,
    infinilm::runtime::Tensor &inputs_embeds,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("Gemma4Unified dynamic multimodal metadata is not recording-qualified");
    }
    const auto shape = inputs_embeds->shape();
    if (shape.size() != 3 || shape[0] != 1) {
        throw std::invalid_argument("Gemma4Unified multimodal forward requires packed [1, tokens, hidden]");
    }
    const size_t token_count = shape[1];
    auto sequence = inputs_embeds->squeeze(0);

    if (input.pixel_values.has_value() && !input.pixel_values->empty()) {
        if (!has_vision_ || !vision_embedder_) {
            throw std::runtime_error("Gemma4Unified received image input without vision_config");
        }
        if (!input.pixel_position_ids.has_value()
            || input.pixel_position_ids->size() != input.pixel_values->size()
            || !input.image_bound.has_value()
            || input.image_bound->size() != input.pixel_values->size()) {
            throw std::invalid_argument("Gemma4Unified image metadata must match pixel_values");
        }
        for (size_t i = 0; i < input.pixel_values->size(); ++i) {
            const auto &pixels = input.pixel_values->at(i);
            const auto &positions = input.pixel_position_ids->at(i);
            if (!pixels || !positions || pixels->device() != runtime.device()
                || positions->device() != runtime.device()) {
                throw std::invalid_argument("Gemma4Unified image tensors must reside on the Runtime device");
            }
            auto projected = vision_embedder_->forward(runtime, pixels, positions);
            const auto [start, end] = read_bound(input.image_bound->at(i), runtime, token_count);
            if (end - start != projected->size(0)) {
                throw std::invalid_argument("Gemma4Unified image token count does not match its placeholder span");
            }
            auto destination = sequence->narrow({{0, start, end - start}});
            destination->copy_from(runtime, projected);
        }
    }

    if (input.audio_features.has_value() && !input.audio_features->empty()) {
        if (!has_audio_ || !embed_audio_) {
            throw std::runtime_error("Gemma4Unified received audio input without audio_config");
        }
        if (!input.audio_bound.has_value()
            || input.audio_bound->size() != input.audio_features->size()) {
            throw std::invalid_argument("Gemma4Unified audio bounds must match audio_features");
        }
        for (size_t i = 0; i < input.audio_features->size(); ++i) {
            const auto &features = input.audio_features->at(i);
            if (!features || features->device() != runtime.device()) {
                throw std::invalid_argument("Gemma4Unified audio tensors must reside on the Runtime device");
            }
            auto projected = embed_audio_->forward(runtime, features);
            const auto [start, end] = read_bound(input.audio_bound->at(i), runtime, token_count);
            if (end - start != projected->size(0)) {
                throw std::invalid_argument("Gemma4Unified audio token count does not match its placeholder span");
            }
            auto destination = sequence->narrow({{0, start, end - start}});
            destination->copy_from(runtime, projected);
        }
    }
}

infinilm::InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (!input.input_ids.has_value() || !input.position_ids.has_value()) {
        throw std::invalid_argument("Gemma4Unified forward requires input_ids and position_ids");
    }

    auto inputs_embeds = language_model_->embed_tokens(*input.input_ids, forward_context);
    if ((input.pixel_values.has_value() && !input.pixel_values->empty())
        || (input.audio_features.has_value() && !input.audio_features->empty())) {
        replace_multimodal_embeds(input, inputs_embeds, forward_context);
    }
    auto saved_visual_ranges = forward_context.attn_metadata.bidirectional_visual_ranges;
    struct RestoreVisualRanges {
        infinilm::global_state::ForwardContext &context;
        std::optional<std::vector<size_t>> saved;
        ~RestoreVisualRanges() { context.attn_metadata.bidirectional_visual_ranges = std::move(saved); }
    } restore{forward_context, std::move(saved_visual_ranges)};
    forward_context.attn_metadata.bidirectional_visual_ranges.reset();
    const auto &config_json = model_config_->get_config_json();
    const auto &text_config = config_json.contains("text_config") ? config_json.at("text_config") : config_json;
    if (text_config.value("use_bidirectional_attention", std::string{}) == "vision"
        && input.image_bound && !input.image_bound->empty()) {
        std::vector<size_t> ranges;
        for (const auto &bound : *input.image_bound) {
            const auto [start, end] = read_bound(bound, runtime, inputs_embeds->size(1));
            ranges.push_back(start);
            ranges.push_back(end);
        }
        forward_context.attn_metadata.bidirectional_visual_ranges = std::move(ranges);
    }
    auto hidden_states = language_model_->forward_embeds(
        inputs_embeds, *input.position_ids, forward_context);
    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                    && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow(
                {{0, 1, num_requests}});
            auto last_token_positions = infinilm::runtime::Tensor::empty(
                runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime,
                infini::ops::Add::DefaultConfig(runtime.device().type()),
                end_offsets, last_token_shift_, last_token_positions);
            INFINILM_TRACE_OP(Add, last_token_positions);
            auto packed_hidden = hidden_states->view(
                {hidden_states->size(1), hidden_states->size(2)});
            auto gathered_hidden = infinilm::runtime::Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)},
                packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime,
                infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                last_token_positions, packed_hidden, gathered_hidden);
            INFINILM_TRACE_OP(Embedding, gathered_hidden);
            lm_head_input = gathered_hidden->view(
                {1, num_requests, hidden_states->size(2)});
        }
    }
    auto logits = lm_head_->forward(runtime, lm_head_input);
    if (softcap_ > 0.0) {
        // HF rounds each operation to the model dtype. In BF16, the cap can
        // create a tie and change greedy argmax, so it must run for all modes.
        const auto config = infini::ops::Config::Automatic();
        infinilm::execution::submit<infini::ops::Div>(
            runtime, config, logits, softcap_, logits);
        INFINILM_TRACE_OP(Div, logits);
        infinilm::execution::submit<infini::ops::Tanh>(
            runtime, config, logits, logits);
        INFINILM_TRACE_OP(Tanh, logits);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, config, logits, softcap_, logits);
        INFINILM_TRACE_OP(Mul, logits);
    }
    return {logits};
}

void Gemma4UnifiedForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    kv_cache_vec = std::move(
        allocate_kv_cache(runtime, rank, cache_config, model_config_, attention_backend));
}

} // namespace infinilm::models::gemma4_unified

namespace {
const bool g_gemma4_unified_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_unified_text",
        infinilm::models::gemma4_unified::create_gemma4_unified_text_model_config);
    return true;
}();
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4_unified,
    infinilm::models::gemma4_unified::Gemma4UnifiedForConditionalGeneration,
    infinilm::models::gemma4_unified::create_gemma4_unified_model_config);
} // namespace
