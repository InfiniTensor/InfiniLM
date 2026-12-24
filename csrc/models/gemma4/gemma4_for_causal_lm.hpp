#pragma once

#include "../../layers/causal_lm_templates/text_causal_lm.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_config.hpp"

namespace infinilm::layers {
class Embedding;
class RMSNorm;
} // namespace infinilm::layers

namespace infinilm::models::gemma4 {

class Gemma4VisionModel;
class Gemma4AudioModel;
class Gemma4MultimodalEmbedder;

// One device-resident block produced by a media encoder and its text projection.
// Starts are relative to the current chunk of a request.
struct ProjectedMediaBlock {
    size_t row;
    size_t start;
    runtime::Tensor features;
    bool vision = true;
};

class Gemma4TextModel : public weights::ModelWeights {
public:
    Gemma4TextModel(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                    const layers::moe::EPConfig &ep_config);

    runtime::Tensor forward(const InfinilmModel::Input &input,
                            global_state::ForwardContext &context) const;
    runtime::Tensor forward_projected(const InfinilmModel::Input &input,
                                      global_state::ForwardContext &context,
                                      std::vector<ProjectedMediaBlock> blocks) const;

    const TextConfig &text_config() const { return config_; }
    const std::vector<Gemma4AttentionSpec> &attention_specs() const { return specs_; }

private:
    class DecoderLayer;

    TextConfig config_;
    std::vector<Gemma4AttentionSpec> specs_;
    std::vector<std::shared_ptr<DecoderLayer>> layers_;
    std::shared_ptr<layers::Embedding> embed_tokens_, embed_tokens_per_layer_;
    std::shared_ptr<layers::RMSNorm> norm_, per_layer_projection_norm_;
    std::shared_ptr<layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<Gemma4VisionModel> vision_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_vision_;
    std::shared_ptr<Gemma4AudioModel> audio_tower_;
    std::shared_ptr<Gemma4MultimodalEmbedder> embed_audio_;
    runtime::Tensor embedding_scale_, ple_embedding_scale_, ple_projection_scale_, ple_sum_scale_;
};

class Gemma4ForCausalLM : public layers::causal_lm_templates::TextCausalLM<Gemma4TextModel> {
public:
    Gemma4ForCausalLM(runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                      const engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
                      const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input, global_state::ForwardContext &context) const override;
    bool supports_kv_only_prepare() const override { return true; }
    void reset_cache(const cache::CacheConfig *config, global_state::ForwardContext &context,
                     backends::AttentionBackend backend, const engine::distributed::RankInfo &rank) override;

private:
    runtime::Tensor softcap_, inv_softcap_;
};

std::shared_ptr<config::ModelConfig> create_gemma4_model_config(std::shared_ptr<config::ModelConfig> config);

} // namespace infinilm::models::gemma4
