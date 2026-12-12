#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * @brief gemma4 multimodal embedding projection (checkpoint prefixes
 *        model.embed_vision / model.embed_audio).
 *
 * HF Gemma4UnifiedMultimodalEmbedder: weight-free RMSNorm (with_scale=False,
 * eps = the multimodal config's rms_norm_eps) followed by a Linear projection
 * without bias.
 * The checkpoint only stores the linear weight `embedding_projection.weight`;
 * the RMSNorm has no parameters (an internal all-ones constant, not bound).
 *
 * forward has been provided since S4-2; the vision
 * (vision_config.rms_norm_eps) and audio (audio_config.rms_norm_eps) variants
 * are instantiated separately with their own eps.
 */
class Gemma4EmbeddingProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4EmbeddingProjection(infinilm::runtime::Runtime &runtime,
                              size_t in_dim,
                              size_t out_dim,
                              double rms_norm_eps,
                              const infinilm::runtime::DataType &dtype);

    // x [*, in_dim] -> weight-free RMSNorm -> Linear -> [*, out_dim]
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x) const;

    size_t in_dim() const { return in_dim_; }
    size_t out_dim() const { return out_dim_; }

protected:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    // All-ones weight of the weight-free RMSNorm (not part of state_dict).
    infinilm::runtime::Tensor pre_norm_ones_;

    size_t in_dim_{0};
    size_t out_dim_{0};
    double rms_norm_eps_{1e-6};
};

} // namespace infinilm::models::gemma4_unified
