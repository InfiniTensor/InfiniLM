#include "qwen3_moe_experts.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include <exception>

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

#include <optional>
#include <string>

namespace infinilm::models::qwen3_moe {

Qwen3MoeExperts::Qwen3MoeExperts(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        const auto &dtype = model_config->get_dtype();
        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");
        const bool ep_enabled = ep_config.backend != layers::moe::EPBackend::Disabled;
        const auto placement = layers::moe::make_expert_placement(ep_config, num_experts_);
        num_local_experts_ = placement.local_num_experts;
        local_expert_start_ = placement.local_expert_start;
        if (ep_enabled) {
            intermediate_size_per_partition_ = intermediate_size;
            expert_tp_rank_ = 0;
            expert_tp_size_ = 1;
        } else {
            if (intermediate_size % static_cast<size_t>(rank_info.tp_size) != 0) {
                throw std::invalid_argument("moe_intermediate_size must be divisible by tensor parallel world size");
            }
            intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(rank_info.tp_size);
            expert_tp_rank_ = static_cast<size_t>(rank_info.tp_rank);
            expert_tp_size_ = static_cast<size_t>(rank_info.tp_size);
        }

        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(num_local_experts_ > 0);
        if (model_config->get_quant_scheme() == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8) {
            if (ep_config.backend != layers::moe::EPBackend::Disabled) {
                throw std::invalid_argument("Qwen3MoE W8A8 experts require EP disabled");
            }
            init_w8a8(runtime, static_cast<int>(rank_info.tp_rank));
            return;
        }

        w1_ = infinilm::weights::Weight(runtime, {num_local_experts_, 2 * intermediate_size_per_partition_, hidden_size_}, dtype);
        this->bind_derived_weight("w1", w1_);
        w2_ = infinilm::weights::Weight(runtime, {num_local_experts_, hidden_size_, intermediate_size_per_partition_}, dtype);
        this->bind_derived_weight("w2", w2_);

        for (size_t local_expert = 0; local_expert < num_local_experts_; ++local_expert) {
            const size_t expert = local_expert_start_ + local_expert;
            auto gate_weight = w1_
                                   ->narrow({{0, local_expert, 1}, {1, 0, intermediate_size_per_partition_}})
                                   ->squeeze(0);
            auto up_weight = w1_
                                 ->narrow({{0, local_expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                                 ->squeeze(0);
            auto down_weight = w2_
                                 ->narrow({{0, local_expert, 1}})
                                   ->squeeze(0);

            const std::string prefix = std::to_string(expert) + ".";
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, expert_tp_rank_, expert_tp_size_));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, expert_tp_rank_, expert_tp_size_));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, expert_tp_rank_, expert_tp_size_));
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

void Qwen3MoeExperts::init_w8a8(infinilm::runtime::Runtime &runtime, int tp_rank) {
    using runtime::DataType;
    using weights::Weight;
    const size_t width = intermediate_size_per_partition_;
    w1_ = Weight(runtime, {num_experts_, hidden_size_, 2 * width}, DataType::kInt8);
    w2_ = Weight(runtime, {num_experts_, width, hidden_size_}, DataType::kInt8);
    w1_scale_ = Weight(runtime, {num_experts_, 2 * width, 1}, DataType::kFloat32);
    w2_scale_ = Weight(runtime, {num_experts_, hidden_size_, 1}, DataType::kFloat32);
    for (size_t e = 0; e < num_experts_; ++e) {
        const std::string prefix = std::to_string(e) + ".";
        const auto bind_column = [&](const char *proj, size_t offset) {
            auto w = w1_->narrow({{0, e, 1}, {2, offset, width}})->squeeze(0);
            auto s = w1_scale_->narrow({{0, e, 1}, {1, offset, width}})->squeeze(0);
            bind_weight(prefix + proj + ".weight", Weight(w, 1, tp_rank, expert_tp_size_));
            bind_weight(prefix + proj + ".weight_scale", Weight(s, 0, tp_rank, expert_tp_size_));
        };
        bind_column("gate_proj", 0);
        bind_column("up_proj", width);
        auto w = w2_->narrow({{0, e, 1}})->squeeze(0);
        auto s = w2_scale_->narrow({{0, e, 1}})->squeeze(0);
        bind_weight(prefix + "down_proj.weight", Weight(w, 0, tp_rank, expert_tp_size_));
        bind_weight(prefix + "down_proj.weight_scale", Weight(s));
    }
}

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {w1_.tensor(), w2_.tensor(), {}, {}, w1_scale_.tensor(), w2_scale_.tensor()};
}

} // namespace infinilm::models::qwen3_moe
