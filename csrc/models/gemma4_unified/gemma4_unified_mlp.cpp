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
    // B2.6（预注册 2026-12-10）：合并 GEMM 的打包输出 [B,S,2*intermediate] 直接进入
    // 融合激活 gelutanh_and_mul（vLLM GeluAndMul 对齐）——gelu(tanh) 回舍后再乘，
    // 与 Gelu→Mul 两段发射逐位一致；每层省 1 次发射。
    auto gate_up = gate_up_proj_->forward(runtime, input);
    auto act_shape = gate_up->shape();
    act_shape.back() /= 2;
    auto act = infinilm::runtime::Tensor::empty(runtime, act_shape, gate_up->dtype());
    infinilm::execution::submit<infini::ops::GelutanhAndMul>(
        runtime, infini::ops::GelutanhAndMul::DefaultConfig(runtime.device().type()),
        gate_up, act);
    INFINILM_TRACE_OP(GelutanhAndMul, act);

    return down_proj_->forward(runtime, act);
}

} // namespace infinilm::models::gemma4_unified
