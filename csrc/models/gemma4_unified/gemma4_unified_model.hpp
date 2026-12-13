#pragma once

#include <cstdint>
#include <memory>

#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class Gemma4TextModel;
class Gemma4VisionPatchTower;
class Gemma4EmbeddingProjection;

/**
 * @brief The "model" subtree of gemma4_unified (checkpoint key prefix
 *        "model.").
 *
 * Bindings (DR-1: original checkpoint keys, no renaming):
 *   model.language_model.*                 text backbone
 *                                          (embed_tokens/layers.N/norm)
 *   model.vision_embedder.*                vision patch tower
 *                                          (patch_ln1/patch_dense/patch_ln2/
 *                                          pos_embedding/pos_norm)
 *   model.embed_vision.embedding_projection.weight  vision projection
 *                                          (weight-free RMSNorm(no scale) ->
 *                                          Linear, no bias)
 *   model.embed_audio.embedding_projection.weight   audio projection
 *                                          (same as above; bound only when
 *                                          the root config contains an
 *                                          audio_config object)
 *
 * Versions: S3=text path; S4-2=vision scatter (visual_token_ranges /
 * image_position_ids); S5=audio scatter - audio placeholder (audio_token_id)
 * positions are found by scanning input_ids inside the model, the same
 * semantics as HF Gemma4UnifiedModel.get_placeholder_mask (precedent and
 * compliance notes in the .cpp comments).
 */
class Gemma4UnifiedModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedModel(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       const engine::distributed::RankInfo &rank,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

protected:
    std::shared_ptr<Gemma4TextModel> language_model_;
    std::shared_ptr<Gemma4VisionPatchTower> vision_embedder_;
    std::shared_ptr<Gemma4EmbeddingProjection> embed_vision_;
    std::shared_ptr<Gemma4EmbeddingProjection> embed_audio_;
    // S5: audio placeholder token id (HF Gemma4UnifiedConfig.audio_token_id,
    // default 258881 in the v5.10.0 dataclass; when config.json does not
    // serialize the key, the HF default applies).
    int64_t audio_token_id_{258881};
    int64_t image_token_id_{258880};
};

} // namespace infinilm::models::gemma4_unified
