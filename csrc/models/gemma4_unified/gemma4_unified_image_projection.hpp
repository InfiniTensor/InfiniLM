#pragma once

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../weights/weights.hpp"

#include "gemma4_unified_norm.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * Encoder-free image path, aligned with
 * `transformers/models/gemma4_unified/modeling_gemma4_unified.py::Gemma4UnifiedVisionEmbedder`
 * and `vllm/model_executor/models/gemma4_unified.py::Gemma4UnifiedVisionEmbedder`.
 *
 * Pixel patches are projected directly into the unified LM embedding space:
 *   LN1 -> Dense -> LN2 -> + factorized 2D pos-embedding -> LN3
 *   -> RMSNorm(no scale) -> Linear
 *
 * The factorized position table is materialised as `(2 * mm_posemb_size,
 * mm_embed_dim)`; the input position indices are already flattened as
 * `pos * 2 + axis` by the processor, so inference stays entirely on device.
 */
class Gemma4UnifiedImageProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedImageProjection(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                 const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &position_indices) const;

private:
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;
    std::shared_ptr<Gemma4RMSNorm> embedding_pre_projection_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    infinilm::weights::Weight pos_embedding_;
    size_t mm_embed_dim_{0};
};

} // namespace infinilm::models::gemma4_unified
