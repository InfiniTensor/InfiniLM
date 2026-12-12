#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class LayerNorm;
}

namespace infinilm::models::gemma4_unified {

/**
 * @brief gemma4 vision patch tower (checkpoint prefix model.vision_embedder.,
 *        forward implemented in S4-2).
 *
 * The patch part of the HF class Gemma4UnifiedVisionEmbedder; encoder-free:
 *   patch_ln1(LN) -> patch_dense(Linear+bias) -> patch_ln2(LN)
 *   -> + factorized 2D pos (pos_embedding[x][0] + [y][1]; invalid
 *      positions (-1,-1) map to zero)
 *   -> pos_norm(LN)
 * (The subsequent weight-free RMSNorm and embedding_projection live in the
 * model.embed_vision subtree.)
 *
 * Input contract (S4-2):
 *   pixel_values       [n_patches, patch_dim] (model dtype; metax has no Cast
 *                      implementation, so no post-hoc conversion is done)
 *   image_position_ids [n_patches, 2] int64: (x, y) coordinates already
 *     clamped to >= 0 by the processor. The HF clamp and valid multiply are
 *     input preprocessing: the -1 padding rows sit at the tail and are
 *     cropped away by the span, so surviving patches are unaffected
 *     (numerically equivalent; disclosed in the PR/REFERENCE).
 *
 * Checkpoint facts (measured in E1 on tiny):
 *   patch_ln1.{weight,bias}   [patch_dim=6912]      patch_dim = (patch_size*pooling_kernel_size)^2*3
 *   patch_dense.{weight,bias} [mm_embed_dim, patch_dim] / [mm_embed_dim]
 *   patch_ln2.{weight,bias}   [mm_embed_dim]
 *   pos_embedding             [mm_posemb_size, 2, mm_embed_dim] (bare
 *                             parameter, no .weight suffix)
 *   pos_norm.{weight,bias}    [mm_embed_dim]
 *
 * eps note: HF uses the torch nn.LayerNorm default eps=1e-5 here (not
 * vision_config.rms_norm_eps, which only serves the weight-free RMSNorm
 * prefix layers) - kept unchanged in the S4 numerical alignment.
 */
class Gemma4VisionPatchTower : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionPatchTower(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> vision_config,
                           const engine::distributed::RankInfo &rank);

    // Single-image patch-tower forward: returns [n_patches, mm_embed_dim]
    // (tail padding rows included; the caller crops to the span).
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &image_position_ids) const;

    size_t patch_dim() const { return patch_dim_; }
    size_t mm_embed_dim() const { return mm_embed_dim_; }
    size_t mm_posemb_size() const { return mm_posemb_size_; }

protected:
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    infinilm::runtime::Tensor pos_embedding_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;

    size_t patch_dim_{0};
    size_t mm_embed_dim_{0};
    size_t mm_posemb_size_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
};

} // namespace infinilm::models::gemma4_unified
