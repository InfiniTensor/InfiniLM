#pragma once

// Top-level Gemma4UnifiedForConditionalGeneration.  Text-only forward is the
// verified minimal loop; multimodal embedder slots are bound so that strict
// checkpoint loading sees all 677 keys.

#include "gemma4_text_model.hpp"
#include "gemma4_multimodal_embedder.hpp"
#include "../../models/infinilm_model.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedForConditionalGeneration : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   infinilm::global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     infinilm::global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

protected:
    std::shared_ptr<Gemma4TextModel> language_model_;
    // Tied head: a ReplicatedLinear whose weight is derived (not loaded).
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    std::shared_ptr<Gemma4VisionEmbedder> vision_embedder_;
    std::shared_ptr<Gemma4MultimodalProjector> embed_vision_;
    std::shared_ptr<Gemma4MultimodalProjector> embed_audio_;
    double final_logit_softcapping_{0.0};
};

} // namespace infinilm::models::gemma4_unified
