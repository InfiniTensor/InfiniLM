#pragma once

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/layer_norm.hpp"
#include "../../weights/weights.hpp"
#include "runtime/dtype.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::runtime {
class Runtime;
class Tensor;
} // namespace infinilm::runtime

namespace infinilm::models::gemma4_unified {

// Encoder-free image patch embedder. It mirrors HuggingFace's
// Gemma4UnifiedVisionEmbedder: LayerNorm -> Dense -> LayerNorm -> factorized
// 2D positional embedding -> LayerNorm -> unit RMSNorm. There is deliberately
// no attention tower here.
class Gemma4UnifiedVisionEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedVisionEmbedder(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config);

    // pixel_values: [num_patches, patch_dim]
    // positions:    [num_patches, 2] int64 pixel-grid (x, y) coordinates.
    //               Only valid patches are expected (no (-1, -1) padding);
    //               every coordinate must be in [0, posemb_size).
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &pixel_values,
        const infinilm::runtime::Tensor &positions) const;

private:
    std::shared_ptr<infinilm::nn::Linear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;
    infinilm::runtime::Tensor pos_embedding_;
    infinilm::runtime::Tensor pos_one_;
    infinilm::runtime::Tensor unit_rms_weight_;
    size_t patch_dim_{0};
    size_t mm_embed_dim_{0};
    size_t posemb_size_{0};
    double rms_norm_eps_{0.0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    const infinilm::runtime::Runtime *construction_owner_{nullptr};
};

// The final multimodal projection (RMSNorm without scale + Linear) shared by
// the vision and audio paths. The checkpoint names this weight
// model.embed_vision.embedding_projection.weight.
class Gemma4UnifiedImageProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedImageProjection(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &inputs) const;

private:
    std::shared_ptr<infinilm::nn::Linear> embedding_projection_;
    infinilm::runtime::Tensor unit_rms_weight_;
    size_t output_proj_dims_{0};
    double rms_norm_eps_{0.0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    const infinilm::runtime::Runtime *construction_owner_{nullptr};
};

} // namespace infinilm::models::gemma4_unified
