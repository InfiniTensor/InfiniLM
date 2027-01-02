#pragma once

#include "../../cache/cache.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_text.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * Gemma 4 Unified (12B) encoder-free conditional generation model.
 *
 * `model_type = gemma4_unified`.  The image and audio paths are light linear
 * projections directly into the shared decoder embedding space; no vision or
 * audio encoder tower is instantiated.
 */
class Gemma4UnifiedForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank,
        backends::AttentionBackend attention_backend,
        const infinilm::layers::moe::EPConfig &ep);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    // Sliding-window static attention needs the engine to publish validated
    // prefill row/past/total metadata; that only happens when the model
    // advertises KV-only prepare support.
    bool supports_kv_only_prepare() const override { return true; }

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

private:
    void replace_multimodal_embeds(const Input &input,
                                   infinilm::runtime::Tensor &inputs_embeds,
                                   infinilm::global_state::ForwardContext &forward_context) const;

    std::shared_ptr<Gemma4UnifiedTextModel> language_model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    std::shared_ptr<Gemma4UnifiedImageProjection> vision_embedder_;
    std::shared_ptr<Gemma4UnifiedAudioProjection> embed_audio_;
    bool has_vision_{false};
    bool has_audio_{false};
    // HF final logit cap: (logits / cap).tanh() * cap, in model dtype.
    double softcap_{0.0};
    // Device int32 constant -1 used to convert packed prefill end offsets
    // into the last-token hidden-state positions for lm_head.
    infinilm::runtime::Tensor last_token_shift_;
};

} // namespace infinilm::models::gemma4_unified
