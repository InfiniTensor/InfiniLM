#pragma once

#include "../../layers/causal_lm_templates/text_causal_lm.hpp"
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../qwen3_5/qwen3_5_vision.hpp"
#include "../qwen3_next/qwen3_next_allocate_kv_cache_tensors.hpp"
#include "qwen4_moe_decoder_layer.hpp"
#include <array>
#include <memory>
#include <vector>

namespace infinilm::models::qwen4_moe {

/// Qwen4 MoE text model: manages [B,S,hc_count*H] hyper-connection flow.
class Qwen4MoeTextModel : public infinilm::weights::ModelWeights {
public:
    Qwen4MoeTextModel(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    // Paged graph prepare backs up and restores the KV write region and the
    // isolated recurrent warmup row, so decode graphs may be captured.
    static constexpr bool kv_only_prepare = true;

    std::vector<infinilm::runtime::Tensor> graph_prepare_state_views(size_t warmup_row) const;

    /// Forward: input -> embeddings -> repeat -> layers -> mixer -> [B,S,H]
    infinilm::runtime::Tensor forward(
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context);

    void reset_cache(
        const cache::CacheConfig *cache_config,
        infinilm::global_state::ForwardContext &forward_context,
        backends::AttentionBackend attention_backend,
        const engine::distributed::RankInfo &rank_info);

protected:
    /// Tile embeddings [B,S,H] -> [B,S,hc_count*H]
    infinilm::runtime::Tensor tile_embeddings(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &embeddings);

    void replace_image_embeddings(
        infinilm::runtime::Tensor &inputs_embeds,
        const infinilm::InfinilmModel::Input &input,
        infinilm::global_state::ForwardContext &forward_context) const;

    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::shared_ptr<qwen3_5::Qwen35VisionModel> visual_;
    std::vector<std::shared_ptr<Qwen4MoeDecoderLayer>> layers_;

    // Final mixer (GatedResidual with use_combine=false)
    std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> mixer_norm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> mixer_down_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> mixer_up_;

    size_t hidden_size_;
    size_t hc_count_;
    size_t hc_hidden_size_;
    size_t hc_lowrank_;
    size_t num_hidden_layers_;
};

/// Top-level Causal LM wrapper.
class Qwen4MoeForCausalLM
    : public infinilm::layers::causal_lm_templates::TextCausalLM<Qwen4MoeTextModel> {
public:
    using Base = infinilm::layers::causal_lm_templates::TextCausalLM<Qwen4MoeTextModel>;
    Qwen4MoeForCausalLM(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank_info,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config)
        : Base(runtime, model_config, rank_info, attention_backend, ep_config) {}

    std::vector<infinilm::runtime::Tensor> graph_prepare_state_views(
        size_t warmup_row) const override {
        return this->model().graph_prepare_state_views(warmup_row);
    }

    void reset_cache(
        const cache::CacheConfig *cache_config,
        infinilm::global_state::ForwardContext &forward_context,
        backends::AttentionBackend attention_backend,
        const engine::distributed::RankInfo &rank_info) override {
        cache::validate_backend_cache_config(cache_config, attention_backend);
        if (cache_config != nullptr) {
            cache::validate_cache_runtime(forward_context.require_runtime(), rank_info);
        }
        if (cache_config == nullptr) {
            this->cache_config_.reset();
        } else {
            this->cache_config_ = cache_config->unique_copy();
        }
        this->model().reset_cache(cache_config, forward_context, attention_backend, rank_info);
    }
};

std::shared_ptr<infinilm::config::ModelConfig> create_qwen4_moe_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::qwen4_moe
