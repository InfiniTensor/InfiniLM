#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "deepseek_v4_attention.hpp"
#include "deepseek_v4_moe.hpp"

namespace infinilm::models::deepseek_v4 {
class DeepseekV4DecoderLayer : public weights::ModelWeights {
public:
    DeepseekV4DecoderLayer(runtime::Runtime &runtime, const config::ModelConfig &config, size_t layer,
                           const engine::distributed::RankInfo &rank, const layers::moe::EPConfig &ep);
    runtime::Tensor forward(runtime::Runtime &runtime, runtime::Tensor x, const runtime::Tensor &ids,
                            const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4LayerState *> &states,
                            const std::vector<runtime::Tensor> &positions, const runtime::Tensor &query_positions, const runtime::Tensor &table,
                            MlaSchedules &schedules, DecodeGraphPlan *plan = nullptr, size_t layer = 0) const;
    size_t ratio() const { return attn_->ratio(); }

private:
    double norm_eps_, hc_eps_;
    int64_t iterations_;
    int64_t peer_group_ = 0, peer_rank_ = 0;
    runtime::Tensor peer_signals_;
    runtime::Tensor attn_norm_, ffn_norm_, attn_fn_, attn_scale_, attn_base_, ffn_fn_, ffn_scale_, ffn_base_;
    std::shared_ptr<DeepseekV4Attention> attn_;
    std::shared_ptr<DeepseekV4MoE> ffn_;
};
} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
#pragma once

#include "../../layers/normalization/rmsnorm.hpp"
#include "deepseek_v4_mla.hpp"
#include "deepseek_v4_moe.hpp"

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

class DeepseekV4DecoderLayer final : public infinilm::weights::ModelWeights {
public:
    DeepseekV4DecoderLayer(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> model_config,
                           size_t layer_idx,
                           const engine::distributed::RankInfo &rank_info,
                           backends::AttentionBackend attention_backend,
                           const layers::moe::EPConfig &ep_config,
                           std::shared_ptr<infinilm::layers::RoPE> rope);

    infinilm::runtime::Tensor forward(const infinilm::runtime::Tensor &positions,
                                      const infinilm::runtime::Tensor &input_ids,
                                      infinilm::runtime::Tensor hidden_states,
                                      infinilm::runtime::Tensor &residual,
                                      infinilm::global_state::ForwardContext &forward_context) const;

private:
    int64_t hc_sinkhorn_iters_{20};
    std::shared_ptr<infinilm::layers::RMSNorm> attn_norm_;
    std::shared_ptr<DeepseekV4MLA> attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> ffn_norm_;
    std::shared_ptr<DeepseekV4MoE> ffn_;
    infinilm::weights::Weight hc_attn_fn_;
    infinilm::weights::Weight hc_ffn_fn_;
    infinilm::weights::Weight hc_attn_base_;
    infinilm::weights::Weight hc_ffn_base_;
    infinilm::weights::Weight hc_attn_scale_;
    infinilm::weights::Weight hc_ffn_scale_;
};

} // namespace infinilm::models::deepseek_v4
#endif
