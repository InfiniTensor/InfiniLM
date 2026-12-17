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
