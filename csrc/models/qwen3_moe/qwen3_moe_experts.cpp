#include "qwen3_moe_experts.hpp"
#include "../../layers/moe/common/prepare_expert_weights.hpp"
#include "../qwen3/layer_quantization.hpp"
#include "../../weights/weights.hpp"
#include "../models_registry.hpp"
#include "../../execution/submit.hpp"
#include "ascend_ops.hpp"
#include <cstdlib>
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
                                 const engine::distributed::RankInfo &rank_info, const layers::moe::EPConfig &ep_config, size_t layer_idx) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {

        const auto &dtype = model_config->get_dtype();
        const int tp_rank = rank_info.tp_rank;
        tp_size_ = rank_info.tp_size;

        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

        grouped_ep_ = ep_config.backend != layers::moe::EPBackend::Disabled
                   && has_grouped_ep(runtime.device().type());
        if (grouped_ep_) {
            const auto *setting = std::getenv("INFINILM_ASCEND_EXPERT_SHARDS");
            ascend_layout_ = ascend_expert_layout(ep_config, num_experts_, intermediate_size, setting ? setting : "1");
            if (ascend_layout_.shards > 1 && dtype != infinilm::runtime::DataType::kBFloat16) {
                throw std::invalid_argument("Sharded Ascend experts require BF16");
            }
        }
        const auto placement = grouped_ep_ ? ascend_layout_.placement : layers::moe::make_expert_placement({}, num_experts_);
        const int shard_rank = grouped_ep_ ? static_cast<int>(ascend_layout_.shard_rank) : tp_rank;
        const int shard_count = grouped_ep_ ? static_cast<int>(ascend_layout_.shards) : tp_size_;
        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(intermediate_size % static_cast<size_t>(shard_count) == 0);
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(shard_count);

        using namespace infinilm::runtime;
        const bool w8a8 = model_config->get_quant_scheme() == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8
                          && !qwen3::keeps_bf16_layer(*model_config, layer_idx);
        const size_t local = placement.local_num_experts;
        const size_t mid = intermediate_size_per_partition_;
        if (w8a8) {
            if (!grouped_ep_ || dtype != DataType::kBFloat16) {
                throw std::invalid_argument("Qwen3 MoE W8A8 requires grouped EP and BF16");
            }
#ifdef INFINILM_QWEN3_MOE_W8A8
            const auto dev = runtime.device().type();
            if (infini::ops::MoeGroupedMatmul::active_implementation_indices(dev).empty()
                || infini::ops::DynamicQuantI8::active_implementation_indices(dev).empty()
                || infini::ops::I8Gemm::active_implementation_indices(dev).empty()
                || infini::ops::PerChannelQuantI8::active_implementation_indices(dev).empty()) {
                throw std::invalid_argument("Missing W8A8 kernels");
            }
#else
            throw std::invalid_argument("Build InfiniOps with the Qwen3 MoE W8A8 profile");
#endif
            gate_up_scale_ = Tensor::empty_parameter(runtime, {local, 2 * mid}, DataType::kFloat32);
            down_scale_ = Tensor::empty_parameter(runtime, {local, hidden_size_}, DataType::kFloat32);
            auto packed = Tensor::empty_parameter(runtime, {local, hidden_size_, 2 * mid}, DataType::kInt8);
            w1_ = infinilm::weights::Weight(packed->permute({0, 2, 1}));
        } else {
            w1_ = infinilm::weights::Weight(runtime, {local, 2 * mid, hidden_size_}, dtype);
        }
        this->bind_derived_weight("w1", w1_);
        if (w8a8 || ascend_layout_.shards >= 4) {
            // Keep output channels contiguous for the narrow down projection.
            // The logical checkpoint view and its sharding axis stay unchanged.
            auto packed = infinilm::runtime::Tensor::empty_parameter(
                runtime, {local, mid, hidden_size_}, w8a8 ? DataType::kInt8 : dtype);
            w2_ = infinilm::weights::Weight(packed->permute({0, 2, 1}));
        } else {
            w2_ = infinilm::weights::Weight(runtime, {placement.local_num_experts, hidden_size_, intermediate_size_per_partition_}, dtype);
        }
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
            if (w8a8) {
                auto scales = gate_up_scale_->narrow({{0, expert, 1}})->view({2 * mid, 1});
                this->bind_weight(prefix + "gate_proj.weight_scale",
                                  weights::Weight(scales->narrow({{0, 0, mid}}), 0, shard_rank, shard_count));
                this->bind_weight(prefix + "up_proj.weight_scale",
                                  weights::Weight(scales->narrow({{0, mid, mid}}), 0, shard_rank, shard_count));
                this->bind_weight(prefix + "down_proj.weight_scale",
                                  weights::Weight(down_scale_->narrow({{0, expert, 1}})->view({hidden_size_, 1})));
            }
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, shard_rank, shard_count));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, shard_rank, shard_count));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, shard_rank, shard_count));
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

void Qwen3MoeExperts::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    if (!quantized()) {
        // Keep the existing channel-sharded transposed down projection intact.
        if (grouped_ep_ && w2_->is_contiguous()) {
            layers::moe::prepare_bf16_experts(runtime, w1_, pre_transpose);
            layers::moe::prepare_bf16_experts(runtime, w2_, pre_transpose);
        }
        return;
    }
    using namespace infinilm::runtime;
    const auto convert = [&](const Tensor &src) {
        auto out = Tensor::empty_parameter(runtime, src->shape(), DataType::kBFloat16);
        execution::submit<infini::ops::Cast>(
            runtime, infini::ops::Cast::DefaultConfig(runtime.device().type()), src, out);
        return out;
    };
    gate_up_bf16_ = convert(gate_up_scale_);
    down_bf16_ = convert(down_scale_);

    layers::moe::prepare_i8_experts(runtime, w1_, pre_transpose);
    layers::moe::prepare_i8_experts(runtime, w2_, pre_transpose);
}

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {static_cast<infinilm::runtime::Tensor>(w1_), static_cast<infinilm::runtime::Tensor>(w2_)};
}

} // namespace infinilm::models::qwen3_moe
