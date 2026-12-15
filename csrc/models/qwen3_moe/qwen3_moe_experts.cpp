#include "qwen3_moe_experts.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include <exception>

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/runtime.hpp"
#include <stdexcept>

#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace infinilm::models::qwen3_moe {

Qwen3MoeExperts::Qwen3MoeExperts(infinilm::runtime::Runtime &runtime, std::shared_ptr<config::ModelConfig> model_config,
                                 const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        const auto &dtype = model_config->get_dtype();
        const int tp_rank = rank_info.tp_rank;
        tp_size_ = rank_info.tp_size;

        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(intermediate_size % static_cast<size_t>(tp_size_) == 0);
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(tp_size_);

        const auto quant_method = model_config->get_quantization_method();
        const bool w8a8 = quant_method->get_quant_scheme() == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8;
        if (w8a8 && (runtime.device().type() != runtime::Device::Type::kMoore || ep_config.backend != layers::moe::EPBackend::Disabled || hidden_size_ % 8 != 0 || intermediate_size_per_partition_ % 8 != 0)) {
            throw std::invalid_argument("W8A8 experts require Moore, disabled expert parallelism, and local projection widths divisible by eight.");
        }
        const auto weight_dtype = w8a8 ? runtime::DataType::kInt8 : dtype;
        w1_ = weights::Weight(runtime, {num_experts_, 2 * intermediate_size_per_partition_, hidden_size_}, weight_dtype);
        this->bind_derived_weight("w1", w1_);
        w2_ = weights::Weight(runtime, {num_experts_, hidden_size_, intermediate_size_per_partition_}, weight_dtype);
        this->bind_derived_weight("w2", w2_);
        if (w8a8) {
            w1_scale_ = weights::Weight(runtime, {num_experts_, 2 * intermediate_size_per_partition_, 1}, runtime::DataType::kFloat32);
            w2_scale_ = weights::Weight(runtime, {num_experts_, hidden_size_, 1}, runtime::DataType::kFloat32);
            this->bind_derived_weight("w1_scale", w1_scale_);
            this->bind_derived_weight("w2_scale", w2_scale_);
        }

        const std::vector<quantization::SplitInfo> splits = {
            {"gate_proj", 0, intermediate_size_per_partition_},
            {"up_proj", intermediate_size_per_partition_, intermediate_size_per_partition_},
        };
        for (size_t expert = 0; expert < num_experts_; ++expert) {
            const std::string prefix = std::to_string(expert) + ".";
            const auto expert_view = [expert](const weights::Weight &packed) {
                return packed->narrow({{0, expert, 1}})->squeeze(0);
            };
            std::unordered_map<std::string, weights::Weight> gate_up = {{"weight", expert_view(w1_)}};
            if (w8a8) {
                gate_up.emplace("weight_scale", expert_view(w1_scale_));
                this->bind_weight(prefix + "down_proj.weight_scale", weights::Weight(expert_view(w2_scale_)));
            }
            for (auto &param : quant_method->split_params(gate_up, splits, 0, tp_rank, tp_size_, -1)) {
                this->bind_weight(prefix + param.full_name, std::move(param.param));
            }
            this->bind_weight(prefix + "down_proj.weight", weights::Weight(expert_view(w2_), 1, tp_rank, tp_size_));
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
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {w1_.tensor(), w2_.tensor(), {}, {}, w1_scale_.tensor(), w2_scale_.tensor()};
}

} // namespace infinilm::models::qwen3_moe
