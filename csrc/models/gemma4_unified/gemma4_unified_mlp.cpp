#include "gemma4_unified_mlp.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include "runtime/device.hpp"
#include "runtime/runtime.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../models/models_registry.hpp"

namespace infinilm::models::gemma4_unified {

Gemma4GeGLUMLP::Gemma4GeGLUMLP(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    (void)layer_idx;
    (void)attention_backend;
    (void)ep_config; // 无 MoE
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        const auto &dtype{model_config->get_dtype()};
        hidden_size_ = model_config->get<size_t>("hidden_size");
        intermediate_size_ = model_config->get<size_t>("intermediate_size");
        if (model_config->get_or<bool>("mlp_bias", false)) {
            throw std::invalid_argument(
                "gemma4_unified checkpoints carry no MLP bias; mlp_bias=true is unsupported");
        }

        const size_t tp_rank = static_cast<size_t>(rank.tp_rank);
        const size_t tp_size = static_cast<size_t>(rank.tp_size);
        if (intermediate_size_ % tp_size != 0) {
            throw std::invalid_argument(
                "gemma4_unified MLP TP geometry is invalid (intermediate_size not divisible by tp_size)");
        }

        // B2.5（预注册 2026-12-10）：P1-A 同款接线——checkpoint 原始键名
        // gate_proj/up_proj 经 register_fn 挂到本节点（不新增前缀），加载时合并为
        // 单 GEMM；权重树/键名校验与逐投影时完全一致。
        auto register_fn = [this](const std::string &name, infinilm::weights::Weight weight) {
            this->bind_weight(name, std::move(weight));
        };
        gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
            runtime, hidden_size_, intermediate_size_, "gate_proj", "up_proj",
            register_fn, model_config->get_quantization_method(),
            /*bias=*/false, dtype, rank);
        down_proj_ = this->bind_child(
            "down_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, intermediate_size_, hidden_size_, false, dtype, tp_rank, tp_size, rank.comm));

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

infinilm::runtime::Tensor Gemma4GeGLUMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    runtime.assertOwnerThread();
    auto input = hidden_states; // 线性层 forward 取非 const 引用
    // B2.5（预注册 2026-12-10）：单 GEMM 产出 [B,S,2*intermediate]，视图切分
    // gate/up（Gelu/Mul 均支持非连续视图；数值=合并 GEMM 累加策略变化，走预注册披露）。
    auto gate_up = gate_up_proj_->forward_split(runtime, input);
    auto gate = std::get<0>(gate_up);
    auto up = std::get<1>(gate_up);

    // gelu_pytorch_tanh：infini::ops::Gelu + approximation "tanh"（gpt2 同款用法）。
    auto act = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        gate, std::string{"tanh"}, act);
    INFINILM_TRACE_OP(Gelu, act);

    auto prod = infinilm::runtime::Tensor::empty(runtime, gate->shape(), gate->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()), act, up, prod);
    INFINILM_TRACE_OP(Mul, prod);

    return down_proj_->forward(runtime, prod);
}

} // namespace infinilm::models::gemma4_unified
