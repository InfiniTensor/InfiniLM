#include "gemma4_for_conditional_generation.hpp"
#include <cstdio>

#include "../../cache/kv_cache.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../models/models_registry.hpp"
#include "../../parallel/topology.hpp"
#include "gemma4_config.hpp"
#include <base/div.h>
#include <base/mul.h>
#include <base/tanh.h>
#include <cmath>
#include <stdexcept>

namespace infinilm::models::gemma4_unified {

Gemma4UnifiedForConditionalGeneration::Gemma4UnifiedForConditionalGeneration(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        model_config_ = model_config;
        auto text_config = std::make_shared<config::ModelConfig>(
            model_config->get_config_json()["text_config"]);
        create_gemma4_unified_text_model_config(text_config);
        Gemma4TextConfig cfg(text_config);
        final_logit_softcapping_ = cfg.final_logit_softcapping();

        language_model_ = this->bind_child(
            "model.language_model",
            std::make_shared<Gemma4TextModel>(
                runtime, text_config, rank_info, attention_backend, ep_config));

        // Tied lm_head: the checkpoint has no lm_head.weight, and Gemma4 ties
        // it to embed_tokens.  Bind the head's weight as a DERIVED weight so it
        // shares the embedding tensor's storage instead of allocating a second
        // vocab-sized matrix (262144 x 3840 bf16 = 1.88 GiB, which does not fit
        // alongside the 22.28 GiB of real weights on a 32 GiB device).
        lm_head_ = this->bind_child(
            "lm_head",
            (infinilm::layers::linear::ReplicatedLinear::arm_skip_next_weight(),
             std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                 runtime, cfg.hidden_size(), cfg.vocab_size(), false,
                 model_config->get_dtype())));
        // Point lm_head.weight at the EMBEDDING storage (not at the head's own
        // freshly allocated matrix).  Re-binding the name replaces the entry in
        // local_weights_, and because `bind_derived_weight` wraps an existing
        // Tensor the head then reads the same bytes as embed_tokens instead of
        // holding a second 262144 x 3840 bf16 matrix (1.88 GiB).
        // The head is a ModelWeights child with its OWN local_weights_ map, so
        // the rebinding must happen on the head (not on `this`).  Replacing the
        // entry drops the head's private 1.88 GiB matrix and makes weight()
        // return the embedding storage.
        lm_head_->tie_weight(language_model_->embed_tokens_weight());

        // Multimodal slots (keys bound even in text-only mode).
        vision_embedder_ = this->bind_child(
            "model.vision_embedder",
            std::make_shared<Gemma4VisionEmbedder>(
                runtime, std::make_shared<config::ModelConfig>(model_config->get_config_json()["vision_config"]), rank_info));
        embed_vision_ = this->bind_child(
            "model.embed_vision",
            std::make_shared<Gemma4MultimodalProjector>(
                runtime, model_config, rank_info, true));
        embed_audio_ = this->bind_child(
            "model.embed_audio",
            std::make_shared<Gemma4MultimodalProjector>(
                runtime, model_config, rank_info, false));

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

InfinilmModel::Output Gemma4UnifiedForConditionalGeneration::forward(
    const Input &input,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto hidden = language_model_->forward(input, forward_context);
    auto e = hidden;
    auto logits = lm_head_->forward(*forward_context.runtime, e);

    // final_logit_softcapping = 30: logits = tanh(logits / 30) * 30.
    // No fused Softcap op in the installed InfiniOps, so compose Div -> Tanh
    // -> Mul using the base ops verified in /root/.infini/include/base/.
    if (final_logit_softcapping_ > 0.0) {
#if defined(INFINI_OPS_HAS_DIV_TANH)
        auto &runtime = *forward_context.runtime;
        auto scaled = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Div>(
            runtime, infini::ops::Div::DefaultConfig(runtime.device().type()),
            logits, static_cast<double>(final_logit_softcapping_), scaled);
        auto tanh = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Tanh>(
            runtime, infini::ops::Tanh::DefaultConfig(runtime.device().type()), scaled, tanh);
        auto capped = infinilm::runtime::Tensor::empty(runtime, logits->shape(), logits->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            tanh, static_cast<double>(final_logit_softcapping_), capped);
        logits = capped;
#else
        throw std::runtime_error(
            "Gemma4: final_logit_softcapping requires Div+Tanh ops absent from the "
            "installed CPU InfiniOps. Rebuild with INFINI_OPS_OPS including div,tanh "
            "and compile with -DINFINI_OPS_HAS_DIV_TANH");
#endif
    }
    return {logits, hidden};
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
    auto text_config = std::make_shared<config::ModelConfig>(
        model_config_->get_config_json()["text_config"]);
    create_gemma4_unified_text_model_config(text_config);
    Gemma4TextConfig cfg(text_config);

    // Gemma4Unified alternates KV geometry per layer: sliding layers use
    // head_dim=256 with 8 KV heads, full layers (i%6==0 or the last layer)
    // use head_dim=512 with 1 KV head.  The generic
    // default_allocate_kv_cache_tensors() applies ONE geometry to all layers,
    // so a full layer ends up narrowing a 256-wide cache with len=512 in
    // do_kv_cache_update() ("Invalid slice [dim=3, start=0, len=512]").
    // Allocate each layer with its own geometry instead.  Batch (dim 1) and
    // cache length (dim 3) stay identical across layers, so static prefill
    // row-layout validation is unaffected.
    const size_t num_layers = cfg.num_layers();
    const size_t max_pos = text_config->get<size_t>("max_position_embeddings");
    const auto dtype = model_config_->get_kv_cache_dtype();
    const parallel::Topology topology(static_cast<size_t>(rank.tp_size),
                                      rank.pp_size, rank.pp_stage);
    const auto [local_layer_begin, local_layer_end] = topology.layer_range(num_layers);

    forward_context.kv_cache_vec.clear();
    forward_context.kv_cache_vec.resize(num_layers);
    for (size_t layer_idx = local_layer_begin; layer_idx < local_layer_end; ++layer_idx) {
        const auto geom = cfg.geometry(layer_idx);
        infinilm::runtime::Tensor kv_cache;
        switch (attention_backend) {
        case backends::AttentionBackend::STATIC_ATTN: {
            auto *scfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
            if (!scfg) {
                throw std::runtime_error("Gemma4 reset_cache: invalid static cache config");
            }
            kv_cache = cache::StaticKVCache::create_layer_kv_cache(
                runtime, rank,
                geom.head_dim, geom.head_dim,
                geom.num_kv_heads, geom.num_kv_heads,
                max_pos, dtype, *scfg);
            break;
        }
        case backends::AttentionBackend::PAGED_ATTN: {
            auto *pcfg = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
            if (!pcfg) {
                throw std::runtime_error("Gemma4 reset_cache: invalid paged cache config");
            }
            kv_cache = cache::PagedKVCache::create_layer_kv_cache(
                runtime, rank,
                geom.head_dim, geom.head_dim,
                geom.num_kv_heads, geom.num_kv_heads,
                dtype, *pcfg);
            break;
        }
        default:
            throw std::runtime_error("Gemma4 reset_cache: unsupported attention backend");
        }
        forward_context.kv_cache_vec[layer_idx] = kv_cache;
    }
}

} // namespace infinilm::models::gemma4_unified
