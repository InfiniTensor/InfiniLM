#include "models/qwen3_moe/qwen3_moe_experts.hpp"
#include "layers/moe/ep/ep_config.hpp"
#include "models/models_registry.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

namespace infinilm::models::qwen3_moe {

Qwen3MoeExperts::Qwen3MoeExperts(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        const auto &dtype = model_config->get_dtype();
        const bool sharded = ep_config.ep_size > 1;
        const int tp_rank = sharded ? 0 : rank_info.tp_rank;
        tp_size_ = sharded ? 1 : rank_info.tp_size;

        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(intermediate_size % static_cast<size_t>(tp_size_) == 0);
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(tp_size_);

        // EP owns whole experts. Checkpoint keys stay global, packed indices are local.
        const auto placement = layers::moe::make_expert_placement(ep_config, num_experts_);
        w1_ = infinilm::weights::Weight(runtime, {placement.local_num_experts, 2 * intermediate_size_per_partition_, hidden_size_}, dtype);
        this->bind_derived_weight("w1", w1_);
        w2_ = infinilm::weights::Weight(runtime, {placement.local_num_experts, hidden_size_, intermediate_size_per_partition_}, dtype);
        this->bind_derived_weight("w2", w2_);

        for (size_t expert = 0; expert < placement.local_num_experts; ++expert) {
            auto gate_weight = w1_
                                   ->narrow({{0, expert, 1}, {1, 0, intermediate_size_per_partition_}})
                                   ->squeeze(0);
            auto up_weight = w1_
                                 ->narrow({{0, expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                                 ->squeeze(0);
            auto down_weight = w2_
                                   ->narrow({{0, expert, 1}})
                                   ->squeeze(0);

            const std::string prefix = std::to_string(placement.local_expert_start + expert) + ".";
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, tp_rank, tp_size_));
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("V2 MoE packed weights device mismatch");
    }
    return {static_cast<infinilm::runtime::Tensor>(w1_), static_cast<infinilm::runtime::Tensor>(w2_)};
}

} // namespace infinilm::models::qwen3_moe
