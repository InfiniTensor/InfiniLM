#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "gemma4_unified_audio_projection.hpp"
#include "gemma4_unified_config.hpp"
#include "gemma4_unified_image_projection.hpp"
#include "gemma4_unified_text.hpp"
#include "runtime/dtype.hpp"

#include <cstddef>
#include <memory>
#include <optional>

namespace infinilm::runtime {
class Runtime;
}
namespace infinilm::cache {
class CacheConfig;
}
namespace infinilm::engine::distributed {
struct RankInfo;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

// Text+image+audio stages of the composite Gemma4-Unified model. The weight
// tree is intentionally `model.language_model.*` plus the encoder-free
// `model.vision_embedder.*` / `model.embed_vision.*` and
// `model.embed_audio.*` children, matching both the released checkpoint and
// the upstream Gemma4UnifiedForConditionalGeneration layout.
class Gemma4UnifiedModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedModel(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       const engine::distributed::RankInfo &rank_info,
                       ::infinilm::backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

    Gemma4UnifiedTextModel &language_model() { return *language_model_; }

private:
    std::shared_ptr<Gemma4UnifiedTextModel> language_model_;
    std::shared_ptr<Gemma4UnifiedVisionEmbedder> vision_embedder_;
    std::shared_ptr<Gemma4UnifiedImageProjection> image_projection_;
    std::shared_ptr<Gemma4UnifiedAudioProjection> audio_projection_;
};

class Gemma4UnifiedForConditionalGeneration : public infinilm::InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        ::infinilm::backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   infinilm::global_state::ForwardContext &forward_context) const override;

    bool supports_kv_only_prepare() const override { return true; }

    void reset_cache(const cache::CacheConfig *cache_config,
                     infinilm::global_state::ForwardContext &forward_context,
                     ::infinilm::backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank_info) override;

private:
    std::shared_ptr<Gemma4UnifiedModel> model_;
    std::shared_ptr<infinilm::nn::Linear> lm_head_;
    Gemma4UnifiedTextSpec spec_;
    infinilm::runtime::Tensor last_token_shift_;
    std::optional<double> final_logit_softcapping_;
    infinilm::runtime::Tensor softcap_mul_in_;
    infinilm::runtime::Tensor softcap_mul_out_;
    infinilm::runtime::Tensor softcap_add_;
};

} // namespace infinilm::models::gemma4_unified
