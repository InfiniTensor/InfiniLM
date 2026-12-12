#pragma once

#include <memory>
#include <vector>

#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class Embedding;
class RMSNorm;
class RoPE;
} // namespace infinilm::layers
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class Gemma4DecoderLayer;
class ProportionalRoPE;

/**
 * @brief gemma4_unified text backbone (checkpoint prefix
 *        model.language_model., numerics brought up in S3, embedding scale
 *        split out in S4).
 *
 * forward: embed_tokens -> x sqrt(hidden) (HF
 * EmbeddedScaledWordEmbedding semantics) -> layers -> final norm.
 * Since S4, "embed + x sqrt(hidden)" is exposed as the separate
 * `embed_scaled` entry: the multimodal path needs to scatter vision/audio
 * features into the scaled embeddings (HF scales before masked_scatter) and
 * then call `forward_embeds` (inputs_embeds already contain the scale, so it
 * is not applied twice).
 * Instances of the two RoPE variants are owned by this class and shared by
 * all layers:
 *   sliding layers -> framework infinilm::layers::RoPE (theta=1e4, full
 *                     width, GPT_NEOX)
 *   global layers  -> ProportionalRoPE (theta=1e6, partial=0.25,
 *                     table-driven)
 *
 * PP/TP: the template PP skeleton is kept (stage 0 binds embed_tokens, the
 * layer range is split proportionally, the last stage binds norm); forward
 * currently supports PP=1 only (PP>1 fails explicitly in forward; the
 * hardening item is DR-9 in the design doc).
 */
class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    // input.input_ids -> embed(+scale) -> layers -> final norm
    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    // Hidden already embedded and scaled by sqrt(hidden) (the S4 entry for
    // inputs_embeds after multimodal scatter; the scale is not reapplied).
    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             const infinilm::runtime::Tensor &position_ids,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    // HF EmbeddedScaledWordEmbedding semantics: embed_tokens(input_ids) x
    // sqrt(hidden) (rounded to the model dtype).
    infinilm::runtime::Tensor embed_scaled(const infinilm::runtime::Tensor &input_ids,
                                           infinilm::runtime::Runtime &runtime) const;

    size_t num_layers() const { return num_hidden_layers_; }
    size_t hidden_size() const { return hidden_size_; }

protected:
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope_;
    std::shared_ptr<ProportionalRoPE> global_rope_;

    size_t num_hidden_layers_{0};
    size_t hidden_size_{0};
    double embed_scale_{1.0};
    // P1-C: the sqrt(hidden) constant scale tensor is cached per shape
    // (decode shapes are fixed, so Fill runs once).
    mutable infinilm::runtime::Tensor embed_scale_tensor_;
    int pp_size_{1};
};

} // namespace infinilm::models::gemma4_unified
