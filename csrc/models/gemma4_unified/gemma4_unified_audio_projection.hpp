#pragma once

#include "../../config/model_config.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../weights/weights.hpp"

#include "gemma4_unified_norm.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * Encoder-free audio path, aligned with
 * `vllm/model_executor/models/gemma4_unified.py` (`embed_audio`) and
 * `transformers/models/gemma4_unified/modeling_gemma4_unified.py`
 * (`Gemma4UnifiedMultimodalEmbedder`).
 *
 * Raw waveform frames are projected directly through RMSNorm(no scale) and a
 * linear layer; there is no mel front-end, conformer, or speech tokenizer.
 */
class Gemma4UnifiedAudioProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedAudioProjection(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                 const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &input_features) const;

private:
    std::shared_ptr<Gemma4RMSNorm> embedding_pre_projection_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
};

} // namespace infinilm::models::gemma4_unified
