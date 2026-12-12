#include "gemma4_unified_mlp.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>

#include "runtime/device.hpp"
#include "runtime/runtime.hpp"

#include <base/gelu.h>
#include <base/mul.h>

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_unified_fused_ops.hpp"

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
    (void)ep_config; // no MoE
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

        // B2.5 (pre-registered 2026-12-10): same wiring as P1-A - the
        // original checkpoint keys gate_proj/up_proj are bound to this node
        // through register_fn (no new prefix) and merged into a single GEMM at
        // load time; the weight tree and key checks are identical to the
        // per-projection layout.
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
    auto input = hidden_states; // linear forward takes a non-const ref
    // B2.6 (pre-registered 2026-12-10): the packed output of the merged GEMM
    // [B,S,2*intermediate] feeds the fused activation gelutanh_and_mul
    // (aligned with vLLM GeluAndMul) - gelu(tanh) is rounded back before the
    // multiply, bit-identical to the two-launch Gelu->Mul sequence, saving one
    // launch per layer.
    auto gate_up = gate_up_proj_->forward(runtime, input);
    auto act_shape = gate_up->shape();
    act_shape.back() /= 2;
    auto act = infinilm::runtime::Tensor::empty(runtime, act_shape, gate_up->dtype());
#if defined(INFINI_OPS_HAS_GELUTANH_AND_MUL)
    if (gemma_fused_ops_enabled(runtime)) {
        infinilm::execution::submit<infini::ops::GelutanhAndMul>(
            runtime, infini::ops::GelutanhAndMul::DefaultConfig(runtime.device().type()),
            gate_up, act);
        INFINILM_TRACE_OP(GelutanhAndMul, act);
        return down_proj_->forward(runtime, act);
    }
#endif
    // Portable fallback (no fused GeGLU in this build/device):
    // gelu(approximate="tanh") rounded to T, then multiply by the up half -
    // the same op boundaries the fused operator replicates.
    const auto last = static_cast<size_t>(gate_up->ndim() - 1);
    const size_t half = static_cast<size_t>(act_shape.back());
    auto gate_view = gate_up->narrow({{last, 0, half}})->contiguous(runtime);
    auto up_view = gate_up->narrow({{last, half, half}})->contiguous(runtime);
    auto gate_act = infinilm::runtime::Tensor::empty(runtime, act_shape, gate_up->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        gate_view, std::string{"tanh"}, gate_act);
    INFINILM_TRACE_OP(Gelu, gate_act);
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        gate_act, up_view, act);
    INFINILM_TRACE_OP(Mul, act);

    return down_proj_->forward(runtime, act);
}

} // namespace infinilm::models::gemma4_unified
