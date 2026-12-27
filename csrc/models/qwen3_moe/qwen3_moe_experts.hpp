#pragma once

#include <infiniccl.h>

#include "infinicore/nn/module.hpp"
#include "infinicore/nn/parameter.hpp"
#include "infinicore/tensor.hpp"

#include <cstddef>
#include <memory>

namespace infinilm::config {
class ModelConfig;
}

namespace infinilm::models::qwen3_moe {

class Qwen3MoeExperts : public infinicore::nn::Module {
public:
    Qwen3MoeExperts(std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const infinicore::Device &device, bool w8a8 = false);

    infinicore::Tensor forward(const infinicore::Tensor &hidden_states,
                               const infinicore::Tensor &top_k_index,
                               const infinicore::Tensor &top_k_weights) const;

private:
    void init_w8a8(const infinicore::Device &device, int tp_rank);
    infinicore::Tensor forward_w8a8(const infinicore::Tensor &hidden_states,
                                    const infinicore::Tensor &top_k_index,
                                    const infinicore::Tensor &top_k_weights) const;
    infinicore::Tensor w1_scale_, w2_scale_, decode_order_;

protected:
    INFINICORE_NN_PARAMETER(w1);
    INFINICORE_NN_PARAMETER(w2);

    size_t num_experts_per_tok_{0};
    size_t num_experts_{0};
    size_t hidden_size_{0};
    size_t intermediate_size_per_partition_{0};
    int tp_size_{1};
    infinicclComm_t communicator_{nullptr};
};

} // namespace infinilm::models::qwen3_moe
