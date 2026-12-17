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
    infinicclComm_t post_comm_ = nullptr;
    double norm_eps_, hc_eps_;
    int64_t iterations_;
    runtime::Tensor attn_norm_, ffn_norm_, attn_fn_, attn_scale_, attn_base_, ffn_fn_, ffn_scale_, ffn_base_;
    std::shared_ptr<DeepseekV4Attention> attn_;
    std::shared_ptr<DeepseekV4MoE> ffn_;
};
} // namespace infinilm::models::deepseek_v4
#endif
