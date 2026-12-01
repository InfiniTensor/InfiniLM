#pragma once

// Lightweight multimodal embedders for Gemma4Unified.  There is NO ViT/audio
// encoder tower: only an MLP "vision_embedder" (9 keys) and one linear
// projection each for vision/audio into the text space.
// Measured checkpoint keys (677 total):
//   model.vision_embedder.patch_ln1.{weight,bias}   [6912]
//   model.vision_embedder.patch_dense.{weight,bias} [3840,6912]
//   model.vision_embedder.patch_ln2.{weight,bias}   [3840]
//   model.vision_embedder.pos_embedding             [1120,2,3840]
//   model.vision_embedder.pos_norm.{weight,bias}    [3840]
//   model.embed_vision.embedding_projection.weight  [3840,3840]
//   model.embed_audio.embedding_projection.weight   [3840,640]

#include "../../weights/weights.hpp"
#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4VisionEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEmbedder(infinilm::runtime::Runtime &runtime,
                         std::shared_ptr<config::ModelConfig> model_config,
                         const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &patches) const;

protected:
    // Standard LayerNorm (with bias) -- NOT RMSNorm. Kept as raw weights to
    // preserve the exact checkpoint keys and the +0 bias convention.
    infinilm::weights::Weight patch_ln1_weight_, patch_ln1_bias_;
    infinilm::weights::Weight patch_dense_weight_, patch_dense_bias_;
    infinilm::weights::Weight patch_ln2_weight_, patch_ln2_bias_;
    infinilm::weights::Weight pos_embedding_;
    infinilm::weights::Weight pos_norm_weight_, pos_norm_bias_;
};

class Gemma4MultimodalProjector : public infinilm::weights::ModelWeights {
public:
    Gemma4MultimodalProjector(infinilm::runtime::Runtime &runtime,
                              std::shared_ptr<config::ModelConfig> model_config,
                              const engine::distributed::RankInfo &rank_info,
                              bool vision); // true = embed_vision, false = embed_audio

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                       const infinilm::runtime::Tensor &embeddings) const;

protected:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> projection_;
    bool vision_;
};

} // namespace infinilm::models::gemma4_unified
