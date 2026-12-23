#pragma once

#include "../../config/model_config.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_attention.hpp"
#include "gemma4_audio.hpp"
#include "gemma4_config.hpp"
#include "gemma4_moe.hpp"
#include "gemma4_vision.hpp"
#include <memory>
#include <optional>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4MLP : public infinilm::weights::ModelWeights {
public:
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        if (gate_up_proj_) {
            result.push_back(gate_up_proj_);
        }
        return result;
    }

    Gemma4MLP(infinilm::runtime::Runtime &runtime,
              size_t hidden_size,
              size_t intermediate_size,
              const infinilm::runtime::DataType &dtype,
              const engine::distributed::RankInfo &rank_info);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    std::shared_ptr<infinilm::layers::linear::GateUpParallelLinear> gate_up_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> down_proj_;
};

class Gemma4DecoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4DecoderLayer(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       size_t layer_idx,
                       const Gemma4Spec &spec,
                       const Gemma4LayerSpec &layer_spec,
                       const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &per_layer_input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    void set_kv_producer(const Gemma4Attention *producer) { self_attn_->set_kv_producer(producer); }
    const Gemma4Attention *attention_ptr() const { return self_attn_.get(); }

private:
    size_t layer_idx_;
    bool use_ple_;
    bool use_moe_;
    bool moe_scaled_{false};
    bool layer_scalar_loaded_{false};
    bool layer_scalar_folded_{false};
    double layer_scalar_value_{1.0};
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<Gemma4Attention> self_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4MLP> mlp_;
    std::shared_ptr<Gemma4Router> router_;
    std::shared_ptr<Gemma4Experts> experts_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_1_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_2_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_input_gate_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_per_layer_input_norm_;
    infinilm::runtime::Tensor layer_scalar_;
    double rms_norm_eps_;
};

class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank_info,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    const infinilm::runtime::Tensor &embed_tokens_weight() const { return embed_tokens_weight_; }
    bool uses_moe() const { return spec_.enable_moe; }

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

private:
    Gemma4Spec spec_;
    bool use_ple_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::shared_ptr<Gemma4VisionTower> vision_tower_;
    std::shared_ptr<Gemma4Embedder> embed_vision_;
    std::shared_ptr<Gemma4AudioTower> audio_tower_;
    std::shared_ptr<Gemma4Embedder> embed_audio_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_per_layer_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> per_layer_model_projection_;
    std::shared_ptr<infinilm::layers::RMSNorm> per_layer_projection_norm_;
    infinilm::runtime::Tensor ple_norm_weight_scaled_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    infinilm::runtime::Tensor embed_tokens_weight_;
};

} // namespace infinilm::models::gemma4
