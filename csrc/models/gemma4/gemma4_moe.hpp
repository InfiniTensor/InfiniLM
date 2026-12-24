#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"

#include <infiniccl.h>
#include <memory>
#include <utility>

namespace infinilm::engine::distributed {
struct RankInfo;
} // namespace infinilm::engine::distributed

namespace infinilm::models::gemma4 {

class Gemma4Router : public weights::ModelWeights {
public:
    Gemma4Router(runtime::Runtime &runtime, size_t hidden_size, const MoeConfig &config,
                 double rms_norm_eps, runtime::DataType dtype);

    // Returns {topk_weights [tokens, k] FP32, topk_ids [tokens, k] int32}.
    std::pair<runtime::Tensor, runtime::Tensor> forward(
        runtime::Runtime &runtime, const runtime::Tensor &hidden_states) const;

private:
    size_t hidden_size_;
    size_t num_experts_;
    size_t top_k_;
    float rms_norm_eps_;
    runtime::DataType dtype_;
    std::shared_ptr<layers::linear::ReplicatedLinear> proj_;
    runtime::Tensor scale_;
    runtime::Tensor per_expert_scale_;
    runtime::Tensor unit_norm_scale_;
    runtime::Tensor root_size_;
};

class Gemma4Experts : public weights::ModelWeights {
public:
    Gemma4Experts(runtime::Runtime &runtime, size_t hidden_size, const MoeConfig &config,
                  runtime::DataType dtype, const engine::distributed::RankInfo &rank,
                  const layers::moe::EPConfig &ep_config);

    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                            const runtime::Tensor &topk_weights,
                            const runtime::Tensor &topk_ids) const;

private:
    size_t hidden_size_;
    size_t num_experts_;
    size_t local_experts_;
    size_t top_k_;
    size_t intermediate_size_;
    size_t ep_size_;
    runtime::DataType dtype_;
    infinicclComm_t comm_ = nullptr;
    runtime::Tensor gate_up_proj_;
    runtime::Tensor down_proj_;
    runtime::Tensor expert_map_;
};

} // namespace infinilm::models::gemma4
