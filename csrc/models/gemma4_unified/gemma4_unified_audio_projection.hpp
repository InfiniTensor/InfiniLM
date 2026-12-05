#pragma once

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"
#include "runtime/dtype.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::runtime {
class Runtime;
class Tensor;
} // namespace infinilm::runtime

namespace infinilm::models::gemma4_unified {

// Encoder-free audio waveform projection. It mirrors the audio branch of
// HuggingFace's Gemma4UnifiedMultimodalEmbedder: unit RMSNorm over each
// 640-sample waveform frame, followed by a bias-free Linear projection into
// the language model embedding space. There is deliberately no audio encoder,
// speech tokenizer or audio decoder.
class Gemma4UnifiedAudioProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAudioProjection(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config);

    // inputs: [num_audio_tokens, audio_embed_dim] bf16 waveform frames.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &inputs) const;

private:
    std::shared_ptr<infinilm::nn::Linear> embedding_projection_;
    infinilm::runtime::Tensor unit_rms_weight_;
    size_t audio_embed_dim_{0};
    size_t output_proj_dims_{0};
    double rms_norm_eps_{0.0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
    const infinilm::runtime::Runtime *construction_owner_{nullptr};
};

} // namespace infinilm::models::gemma4_unified
