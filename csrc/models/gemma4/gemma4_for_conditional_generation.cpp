#include "gemma4_for_conditional_generation.hpp"
#include "../../cache/kv_cache.hpp"
#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_ops.hpp"
#include <base/add.h>
#include <base/embedding.h>

#include <cmath>
#include <exception>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {

Gemma4ForCausalLM::Gemma4ForCausalLM(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument("Gemma4 initial adaptation supports tp=1, pp=1");
    }
    try {
        model_config_ = model_config;
        final_logit_softcapping_ = parse_gemma4_spec(*model_config).final_logit_softcapping;
        model_ = this->bind_child(
            "model", std::make_shared<Gemma4TextModel>(
                         runtime, model_config, rank_info, attention_backend, ep_config));
        int32_t shift_value = -1;
        infinilm::runtime::Tensor shift_host = infinilm::runtime::Tensor::from_blob(
            &shift_value, {1}, infinilm::runtime::DataType::kInt32,
            infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
        last_token_shift_ = infinilm::runtime::Tensor::empty(
            runtime, {1}, infinilm::runtime::DataType::kInt32);
        last_token_shift_->copy_from(runtime, shift_host);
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

void Gemma4ForCausalLM::reset_cache(
    const cache::CacheConfig *cache_config,
    infinilm::global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank_info) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        cache_config_.reset();
        forward_context.kv_cache_vec.clear();
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank_info);
    const Gemma4Spec spec = parse_gemma4_spec(*model_config_);
    if (spec.layers.size() != spec.num_hidden_layers) {
        throw std::runtime_error("Gemma4 cache allocation requires a layer per decoder layer");
    }
    const auto kv_dtype = model_config_->get_kv_cache_dtype();
    std::vector<infinilm::runtime::Tensor> kv_cache_vec(spec.num_hidden_layers);
    try {
        const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
        const auto *paged_cfg = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
        for (size_t i = 0; i < spec.num_hidden_layers; ++i) {
            const auto &layer = spec.layers[i];
            if (layer.kv_shared) {
                if (layer.kv_producer_layer >= i) {
                    throw std::logic_error("Gemma4 shared KV producer must precede its consumer layer");
                }
                kv_cache_vec[i] = kv_cache_vec[layer.kv_producer_layer];
                continue;
            }
            switch (attention_backend) {
            case backends::AttentionBackend::STATIC_ATTN:
                if (static_cfg == nullptr) {
                    throw std::invalid_argument("Gemma4 static attention requires StaticKVCacheConfig");
                }
                kv_cache_vec[i] = cache::StaticKVCache::create_layer_kv_cache(
                    runtime, rank_info,
                    layer.head_dim, layer.head_dim,
                    layer.num_kv_heads, layer.num_kv_heads,
                    spec.max_position_embeddings, kv_dtype, *static_cfg);
                break;
            case backends::AttentionBackend::PAGED_ATTN:
            case backends::AttentionBackend::FLASH_ATTN:
                if (paged_cfg == nullptr) {
                    throw std::invalid_argument("Gemma4 paged/flash attention requires PagedKVCacheConfig");
                }
                kv_cache_vec[i] = cache::PagedKVCache::create_layer_kv_cache(
                    runtime, rank_info,
                    layer.head_dim, layer.head_dim,
                    layer.num_kv_heads, layer.num_kv_heads,
                    kv_dtype, *paged_cfg);
                break;
            default:
                throw std::invalid_argument("Gemma4 unsupported attention backend for cache");
            }
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
        forward_context.kv_cache_vec = std::move(kv_cache_vec);
        cache_config_ = cache_config->unique_copy();
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::InfinilmModel::Output Gemma4ForCausalLM::forward(
    const infinilm::InfinilmModel::Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (forward_context.runtime == nullptr) {
        throw std::invalid_argument("Gemma4 forward requires an explicit Runtime");
    }
    auto &runtime = *forward_context.runtime;
    runtime.assertOwnerThread();
    auto hidden_states = model_->forward(input, forward_context);

    auto lm_head_input = hidden_states;
    if (!input.sample_all_positions && input.input_offsets.has_value()) {
        const size_t num_requests = input.input_offsets.value()->numel() - 1;
        const bool is_packed_prefill = hidden_states->ndim() == 3
                                    && hidden_states->size(0) == 1
                                    && hidden_states->size(1) > num_requests;
        if (is_packed_prefill) {
            auto end_offsets = input.input_offsets.value()->narrow({{0, 1, num_requests}});
            auto last_token_positions = infinilm::runtime::Tensor::empty(
                runtime, end_offsets->shape(), end_offsets->dtype());
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                end_offsets, last_token_shift_, last_token_positions);
            auto packed_hidden = hidden_states->view(
                {hidden_states->size(1), hidden_states->size(2)});
            auto gathered_hidden = infinilm::runtime::Tensor::empty(
                runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
            infinilm::execution::submit<infini::ops::Embedding>(
                runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                last_token_positions, packed_hidden, gathered_hidden);
            lm_head_input = gathered_hidden->view({1, num_requests, hidden_states->size(2)});
        }
    }

    auto embedding_weight = model_->embed_tokens_weight();
    const float lm_alpha = (final_logit_softcapping_ > 0.0)
                               ? static_cast<float>(1.0 / final_logit_softcapping_)
                               : 1.0f;
    auto logits = infinilm::layers::linear::dense_projection(
        runtime, lm_head_input, embedding_weight,
        std::optional<infinilm::runtime::Tensor>{}, lm_alpha,
        std::optional<infinilm::runtime::DataType>{}, false,
        infinilm::runtime::Tensor{});

    if (final_logit_softcapping_ > 0.0) {
        const double cap = final_logit_softcapping_;
        logits = gemma4_tanh(runtime, logits);
        logits = gemma4_mul_scalar(runtime, logits, cap);
    }
    return {logits, hidden_states};
}

} // namespace infinilm::models::gemma4

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForCausalLM,
    infinilm::models::gemma4::create_gemma4_model_config);
} // namespace
