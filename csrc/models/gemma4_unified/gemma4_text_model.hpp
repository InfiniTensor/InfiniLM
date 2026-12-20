#pragma once

// Text backbone (no lm_head): embed_tokens -> 48 Gemma4DecoderLayer -> norm.
// Mirrors HF Gemma4UnifiedTextModel.forward with num_kv_shared_layers==0.

#include "../../layers/embedding/embedding.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_decoder_layer.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor forward_embeds(
        const infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::runtime::Tensor &position_ids,
        infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor embed_tokens(
        const infinilm::runtime::Tensor &input_ids,
        infinilm::global_state::ForwardContext &forward_context) const;

    // Tied-head support: lm_head shares this storage instead of allocating a
    // second vocab-sized matrix.  See gemma4_for_conditional_generation.cpp.
    infinilm::runtime::Tensor embed_tokens_weight() const {
        return embed_tokens_->weight();
    }

    // Test/diagnostic hook: when set, forward_hidden() reports per-layer
    // last-token hidden statistics through this callback (layer index, mean,
    // std, first four values).  Null by default, so production paths are
    // unchanged.  Used by the C550 alignment harness to diff against HF.
    using LayerProbe = void (*)(size_t layer_idx, const float *stats, void *user);
    void set_layer_probe(LayerProbe probe, void *user) {
        layer_probe_ = probe;
        layer_probe_user_ = user;
    }

protected:
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;

private:
    infinilm::runtime::Tensor forward_hidden(
        const infinilm::runtime::Tensor &positions,
        infinilm::runtime::Tensor hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    size_t hidden_size_{0};
    LayerProbe layer_probe_{nullptr};
    void *layer_probe_user_{nullptr};
};

} // namespace infinilm::models::gemma4_unified
