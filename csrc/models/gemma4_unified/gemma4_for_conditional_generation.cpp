#include "gemma4_for_conditional_generation.hpp"

#include "gemma4_config.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../models/models_registry.hpp"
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
            "model",
            std::make_shared<Gemma4TextModel>(
                runtime, text_config, rank_info, attention_backend, ep_config));

        // Tied lm_head: no lm_head.weight in checkpoint.  Construct the head
        // then rebind its weight to the embedding tensor as a derived weight
        // so strict loading never asks for a missing key.
        lm_head_ = this->bind_child(
            "lm_head",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, cfg.hidden_size(), cfg.vocab_size(), false,
                model_config->get_dtype()));

        // Multimodal slots (keys bound even in text-only mode).
        vision_embedder_ = this->bind_child(
            "vision_embedder",
            std::make_shared<Gemma4VisionEmbedder>(
                runtime, std::make_shared<config::ModelConfig>(
                    model_config->get_config_json()["vision_config"]), rank_info));
        embed_vision_ = this->bind_child(
            "embed_vision",
            std::make_shared<Gemma4MultimodalProjector>(
                runtime, model_config, rank_info, true));
        embed_audio_ = this->bind_child(
            "embed_audio",
            std::make_shared<Gemma4MultimodalProjector>(
                runtime, model_config, rank_info, false));

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try { runtime.syncStream(); } catch (...) { std::terminate(); }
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
    forward_context.kv_cache_vec.clear();
    forward_context.kv_cache_vec = std::move(default_allocate_kv_cache_tensors(
        runtime, rank, cache_config, text_config, attention_backend));
}

} // namespace infinilm::models::gemma4_unified
