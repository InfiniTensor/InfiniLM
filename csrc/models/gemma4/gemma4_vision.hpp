#pragma once

#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

namespace infinilm::nn {
class Linear;
}

namespace infinilm::models::gemma4 {

class ClippableLinear : public weights::ModelWeights {
public:
    ClippableLinear(runtime::Runtime &runtime, size_t input, size_t output, runtime::DataType dtype, bool clipped);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &input) const;

private:
    std::shared_ptr<nn::Linear> linear_;
    runtime::Tensor input_min_, input_max_, output_min_, output_max_;
};

class Gemma4VisionModel : public weights::ModelWeights {
public:
    Gemma4VisionModel(runtime::Runtime &runtime, const VisionConfig &config, runtime::DataType dtype);

    // Each image supplies [patches, 3 * patch_size^2] pixels and [patches, 2]
    // int64 (x, y) coordinates. Images can have different complete patch grids.
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &pixels,
                            const runtime::Tensor &positions, size_t soft_tokens) const;

private:
    class PatchEmbedder;
    class Encoder;
    VisionConfig config_;
    runtime::DataType dtype_;
    std::shared_ptr<PatchEmbedder> patch_embedder_;
    std::shared_ptr<Encoder> encoder_;
    runtime::Tensor std_bias_, std_scale_;
};

class Gemma4MultimodalEmbedder : public weights::ModelWeights {
public:
    Gemma4MultimodalEmbedder(runtime::Runtime &runtime, const VisionConfig &vision,
                             size_t text_hidden_size, runtime::DataType dtype);
    Gemma4MultimodalEmbedder(runtime::Runtime &runtime, size_t input_size, double eps,
                             size_t text_hidden_size, runtime::DataType dtype);
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &features) const;

private:
    float epsilon_;
    runtime::Tensor unit_scale_;
    std::shared_ptr<nn::Linear> projection_;
};

std::vector<runtime::Tensor> gemma4_vision_attention_bias(runtime::Runtime &runtime,
                                                          const std::vector<size_t> &vision_blocks,
                                                          size_t keys, size_t window, runtime::DataType dtype);

// Q, K and V have [tokens, heads, head_dim] layout.
runtime::Tensor gemma4_dense_attention(runtime::Runtime &runtime, const runtime::Tensor &query,
                                       const runtime::Tensor &key, const runtime::Tensor &value,
                                       const std::vector<runtime::Tensor> &bias_tiles = {});

} // namespace infinilm::models::gemma4
