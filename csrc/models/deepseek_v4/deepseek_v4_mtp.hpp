#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../infinilm_model.hpp"
#include "deepseek_v4_decoder_layer.hpp"

namespace infinilm::models::deepseek_v4 {
class DeepseekV4MTP : public DeepseekV4DecoderLayer {
public:
    DeepseekV4MTP(runtime::Runtime &runtime, const config::ModelConfig &config,
                  const runtime::Tensor &embed, const runtime::Tensor &head,
                  const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep);
    InfinilmModel::Output forward(runtime::Runtime &runtime, const runtime::Tensor &ids,
                                  const runtime::Tensor &hidden, const std::vector<size_t> &starts,
                                  const std::vector<cache::DeepseekV4Cache *> &states,
                                  const runtime::Tensor &query_positions, const runtime::Tensor &table,
                                  bool sample_all_positions, bool return_all_hidden_states, MlaSchedules &schedules,
                                  DecodeGraphPlan *plan = nullptr) const;

private:
    double norm_eps_, hc_eps_;
    runtime::Tensor embed_, head_, enorm_, hnorm_, norm_, hc_fn_, hc_scale_, hc_base_;
    std::shared_ptr<nn::BaseLinear> e_proj_, h_proj_;
};
} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
#pragma once

#include "../../layers/embedding/embedding.hpp"
#include "deepseek_v4_decoder_layer.hpp"

namespace infinilm::global_state {
struct ForwardContext;
}
namespace infinilm::engine::distributed {
struct RankInfo;
}
namespace infinilm::backends {
enum class AttentionBackend;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::deepseek_v4 {

class DeepseekV4MTP final : public infinilm::weights::ModelWeights {
public:
    DeepseekV4MTP(infinilm::runtime::Runtime &runtime,
                  std::shared_ptr<infinilm::config::ModelConfig> model_config,
                  const engine::distributed::RankInfo &rank_info,
                  backends::AttentionBackend attention_backend,
                  const layers::moe::EPConfig &ep_config,
                  std::shared_ptr<infinilm::layers::RoPE> rope);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &input_ids,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    infinilm::runtime::Tensor logits(infinilm::runtime::Runtime &runtime,
                                     const infinilm::runtime::Tensor &hidden_states) const;

private:
    int64_t hc_sinkhorn_iters_{20};
    std::shared_ptr<DeepseekV4MLA> attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> attn_norm_;
    std::shared_ptr<DeepseekV4MoE> ffn_;
    std::shared_ptr<infinilm::layers::RMSNorm> ffn_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> enorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> hnorm_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> e_proj_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> h_proj_;
    std::shared_ptr<infinilm::layers::linear::BaseLinear> head_;
    size_t head_tp_size_{1};
    infinicclComm_t head_tp_comm_{nullptr};
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    std::shared_ptr<infinilm::layers::Embedding> emb_;
    infinilm::weights::Weight hc_attn_fn_;
    infinilm::weights::Weight hc_ffn_fn_;
    infinilm::weights::Weight hc_head_fn_;
    infinilm::weights::Weight hc_attn_base_;
    infinilm::weights::Weight hc_ffn_base_;
    infinilm::weights::Weight hc_head_base_;
    infinilm::weights::Weight hc_attn_scale_;
    infinilm::weights::Weight hc_ffn_scale_;
    infinilm::weights::Weight hc_head_scale_;
    infinilm::runtime::Tensor hc_head_rms_weight_;
    size_t hidden_size_{0};
    size_t hc_mult_{4};
    double norm_eps_{1e-6};
    double hc_eps_{1e-6};
};

} // namespace infinilm::models::deepseek_v4
#endif
