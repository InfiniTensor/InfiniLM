#include <dlfcn.h>
#include <cstdlib>
#include <cstdio>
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

        using infinilm::runtime::DataType;
        const bool w8a8 = model_config->get_quant_scheme() == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8;
        if (w8a8 && (runtime.device().type() != infinilm::runtime::Device::Type::kHygon || ep_config.backend != layers::moe::EPBackend::Disabled || model_config->get_dtype() != DataType::kBFloat16)) {
            throw std::invalid_argument("Qwen3MoE W8A8 requires Hygon, BF16 activations and TP expert placement");
        }
        const auto dtype = w8a8 ? DataType::kInt8 : model_config->get_dtype();
        const int tp_rank = rank_info.tp_rank;
        tp_size_ = rank_info.tp_size;

        num_experts_ = model_config->get<size_t>("num_experts");
        num_experts_per_tok_ = model_config->get<size_t>("num_experts_per_tok");
        hidden_size_ = model_config->get<size_t>("hidden_size");
        const size_t intermediate_size = model_config->get<size_t>("moe_intermediate_size");

        ASSERT((num_experts_ > 0) && (num_experts_per_tok_ > 0) && (num_experts_per_tok_ <= num_experts_));
        ASSERT(intermediate_size % static_cast<size_t>(tp_size_) == 0);
        intermediate_size_per_partition_ = intermediate_size / static_cast<size_t>(tp_size_);

        w1_ = infinilm::weights::Weight(runtime, {num_experts_, 2 * intermediate_size_per_partition_, hidden_size_}, dtype);
        this->bind_derived_weight("w1", w1_);
        w2_ = infinilm::weights::Weight(runtime, {num_experts_, hidden_size_, intermediate_size_per_partition_}, dtype);
        this->bind_derived_weight("w2", w2_);

        if (w8a8) {
            gate_up_scale_ = infinilm::weights::Weight(runtime, {num_experts_, 2 * intermediate_size_per_partition_, 1}, DataType::kFloat32);
            down_scale_ = infinilm::weights::Weight(runtime, {num_experts_, hidden_size_, 1}, DataType::kFloat32);
            this->bind_derived_weight("gate_up_scale", gate_up_scale_);
            this->bind_derived_weight("down_scale", down_scale_);
        }

        for (size_t expert = 0; expert < num_experts_; ++expert) {
            auto gate_weight = w1_
                                   ->narrow({{0, expert, 1}, {1, 0, intermediate_size_per_partition_}})
                                   ->squeeze(0);
            auto up_weight = w1_
                                 ->narrow({{0, expert, 1}, {1, intermediate_size_per_partition_, intermediate_size_per_partition_}})
                                 ->squeeze(0);
            auto down_weight = w2_
                                   ->narrow({{0, expert, 1}})
                                   ->squeeze(0);

            const std::string prefix = std::to_string(expert) + ".";
            this->bind_weight(
                prefix + "gate_proj.weight",
                infinilm::weights::Weight(gate_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "up_proj.weight",
                infinilm::weights::Weight(up_weight, 0, tp_rank, tp_size_));
            this->bind_weight(
                prefix + "down_proj.weight",
                infinilm::weights::Weight(down_weight, 1, tp_rank, tp_size_));
            if (w8a8) {
                // Gate and up are column-parallel. Down splits its inputs, so
                // every rank needs the full vector of per-output scales.
                const auto width = intermediate_size_per_partition_;
                auto gate = gate_up_scale_->narrow({{0, expert, 1}, {1, 0, width}})->squeeze(0);
                auto up = gate_up_scale_->narrow({{0, expert, 1}, {1, width, width}})->squeeze(0);
                auto down = down_scale_->narrow({{0, expert, 1}})->squeeze(0);
                this->bind_weight(prefix + "gate_proj.weight_scale", infinilm::weights::Weight(gate, 0, tp_rank, tp_size_));
                this->bind_weight(prefix + "up_proj.weight_scale", infinilm::weights::Weight(up, 0, tp_rank, tp_size_));
                this->bind_weight(prefix + "down_proj.weight_scale", infinilm::weights::Weight(down));
            }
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

void Qwen3MoeExperts::process_weights_after_loading(infinilm::runtime::Runtime &rt, bool) {
    using namespace infinilm::runtime;
    rt.assertOwnerThread();
    auto a=w1_.tensor();
    auto b=w2_.tensor();
    if (!std::getenv("BW_PM") || rt.device().type()!=Device::Type::kHygon ||
        !a || !b || a->shape()!=Shape{128,192,2048} || b->shape()!=Shape{128,2048,96} ||
        a->dtype()!=DataType::kBFloat16 || b->dtype()!=DataType::kBFloat16 ||
        !a->is_contiguous() || !b->is_contiguous()) return;
    using Fn=int(*)(void*,void*,void*,void*,void*);
    static Fn pack=reinterpret_cast<Fn>(dlsym(RTLD_DEFAULT,"bw_pack"));
    if(!pack || rt.device()!=a->device() || rt.device()!=b->device() || rt.isGraphRecording())
        throw std::runtime_error("BW_PM requires rank-local post-load conversion");
    if(!tiled_w13_)tiled_w13_=Tensor::empty(rt,a->shape(),a->dtype());
    if(!tiled_w2_)tiled_w2_=Tensor::empty(rt,b->shape(),b->dtype());
    if(pack(reinterpret_cast<void*>(rt.stream()),a->data(),b->data(),tiled_w13_->data(),tiled_w2_->data()))
        throw std::runtime_error("BW_PM conversion failed");
    static thread_local bool logged=false;
    if(!logged){fprintf(stderr,"BW_PM expert tiles dev=%d\n",int(rt.device().index()));logged=true;}
}

infinilm::layers::moe::MoeWeights Qwen3MoeExperts::moe_weights(infinilm::runtime::Runtime &runtime) const {
    runtime.assertOwnerThread();
    if (w1_->device() != runtime.device() || w2_->device() != runtime.device()) {
        throw std::invalid_argument("Legacy MoE packed weights device mismatch");
    }
    return {w1_.tensor(), w2_.tensor(), {}, {}, gate_up_scale_.tensor(), down_scale_.tensor(), tiled_w13_, tiled_w2_};
}

} // namespace infinilm::models::qwen3_moe
