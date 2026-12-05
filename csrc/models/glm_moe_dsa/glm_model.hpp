#pragma once
#include "../../layers/embedding/embedding.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "../infinilm_model.hpp"
#include "glm_attention.hpp"
#include "glm_dsa_allocate_cache_tensors.hpp"
#include "glm_moe.hpp"
#include "runtime/tensor.hpp"
#include <memory>
#include <string>

namespace infinilm::models::glm_moe_dsa {

// One GLM decoder layer: RMSNorm -> MLA (q_lora + DSA-ready) -> RMSNorm ->
// dense MLP (first `first_k_dense_replace` layers / `mlp_layer_types` dense)
// or W4A8 routed MoE with one shared expert.
class GlmDecoder : public infinilm::weights::ModelWeights {
public:
    GlmDecoder(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> model_config,
               size_t layer_idx, const engine::distributed::RankInfo &rank_info,
               backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config);
    std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward(
        const infinilm::runtime::Tensor &positions, infinilm::runtime::Tensor &hidden_states,
        infinilm::runtime::Tensor &residual, infinilm::global_state::ForwardContext &forward_context) const;

private:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<GlmMLAAttention> self_attn_;
    std::shared_ptr<GlmDenseMLP> dense_mlp_;
    std::shared_ptr<GlmMoE> moe_mlp_;
    bool use_moe_{false};
};

class GlmModel : public infinilm::weights::ModelWeights {
public:
    GlmModel(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> model_config,
             const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
             const layers::moe::EPConfig &ep_config);
    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;
    size_t num_hidden_layers() const { return layers_.size(); }

private:
    void prepare_dsa_forward_(infinilm::runtime::Runtime &runtime,
                              const infinilm::InfinilmModel::Input &input,
                              infinilm::global_state::ForwardContext &forward_context) const;

    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<GlmDecoder>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    bool use_dsa_{false};
    size_t index_topk_{0};
};

class GlmForCausalLM : public infinilm::InfinilmModel {
public:
    GlmForCausalLM(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> model_config,
                   const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                   const layers::moe::EPConfig &ep_config, bool use_mla);
    Output forward(const Input &input, infinilm::global_state::ForwardContext &forward_context) const override;
    bool supports_kv_only_prepare() const override;
    void reset_cache(const cache::CacheConfig *cache_config, global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend, const engine::distributed::RankInfo &rank) override;

private:
    std::shared_ptr<GlmModel> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
};

std::shared_ptr<infinilm::config::ModelConfig> create_glm_config(std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::glm_moe_dsa
