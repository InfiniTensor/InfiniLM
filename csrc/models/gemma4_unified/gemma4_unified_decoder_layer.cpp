#include "gemma4_unified_decoder_layer.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_mlp.hpp"
#include "gemma4_unified_rope.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Tensor add_rt(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()), a, b, out);
    INFINILM_TRACE_OP(Add, out);
    return out;
}

} // namespace

Gemma4DecoderLayer::Gemma4DecoderLayer(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config,
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope,
    std::shared_ptr<ProportionalRoPE> global_rope)
    : layer_idx_(layer_idx) {
    models::validate_runtime_construction(model_config, runtime, rank);
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");

        input_layernorm_ = this->bind_child(
            "input_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, rms_norm_eps, dtype));
        post_attention_layernorm_ = this->bind_child(
            "post_attention_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, rms_norm_eps, dtype));
        pre_feedforward_layernorm_ = this->bind_child(
            "pre_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, rms_norm_eps, dtype));
        post_feedforward_layernorm_ = this->bind_child(
            "post_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, hidden_size, rms_norm_eps, dtype));

        // checkpoint 原始键名为裸 "layer_scalar"（[1] 标量）。
        layer_scalar_ = this->bind_weight(
            "layer_scalar", infinilm::weights::Weight(runtime, {1}, dtype));

        self_attn_ = this->bind_child(
            "self_attn",
            std::make_shared<Gemma4Attention>(
                runtime, model_config, layer_idx, rank, attention_backend, ep_config,
                std::move(sliding_rope), std::move(global_rope)));
        mlp_ = this->bind_child(
            "mlp",
            std::make_shared<Gemma4GeGLUMLP>(runtime, model_config, layer_idx, rank, attention_backend, ep_config));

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

void Gemma4DecoderLayer::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    runtime.assertOwnerThread();
    (void)pre_transpose; // 标量权重不受 pre_transpose 重排影响
    if (!layer_scalar_) {
        throw std::logic_error("gemma4_unified layer_scalar is not bound");
    }
    // [1] 标量权重读回宿主一次（权重预处理，非运行时张量计算路径）。
    const auto dtype = layer_scalar_->dtype();
    if (dtype == infinilm::runtime::DataType::kFloat32) {
        float value = 1.0f;
        runtime.memcpyD2H(&value, layer_scalar_->data(), sizeof(float));
        layer_scalar_value_ = static_cast<double>(value);
    } else if (dtype == infinilm::runtime::DataType::kBFloat16) {
        bf16_t value = ::utils::cast<bf16_t, float>(1.0f);
        runtime.memcpyD2H(&value, layer_scalar_->data(), sizeof(bf16_t));
        layer_scalar_value_ = static_cast<double>(::utils::cast<float, bf16_t>(value));
    } else if (dtype == infinilm::runtime::DataType::kFloat16) {
        fp16_t value = ::utils::cast<fp16_t, float>(1.0f);
        runtime.memcpyD2H(&value, layer_scalar_->data(), sizeof(fp16_t));
        layer_scalar_value_ = static_cast<double>(::utils::cast<float, fp16_t>(value));
    } else {
        throw std::runtime_error("gemma4_unified layer_scalar dtype is unsupported");
    }
}

infinilm::runtime::Tensor Gemma4DecoderLayer::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();

    auto residual = hidden_states;
    auto hidden = input_layernorm_->forward(runtime, hidden_states);
    hidden = self_attn_->forward(positions, hidden, forward_context);
    hidden = post_attention_layernorm_->forward(runtime, hidden);
    hidden = add_rt(runtime, residual, hidden); // residual + post_attn_ln(attn)

    residual = hidden;
    hidden = pre_feedforward_layernorm_->forward(runtime, hidden);
    hidden = mlp_->forward(runtime, hidden);
    hidden = post_feedforward_layernorm_->forward(runtime, hidden);
    hidden = add_rt(runtime, residual, hidden); // residual + post_ff_ln(mlp)

    // × layer_scalar：常量缩放张量按形状缓存（P1-C；值已在 finalize 钩子读回宿主）。
    // decode 形状固定 → 只 Fill 一次，之后每 token 只发 Mul；prefill 形状变化时重建一次。
    // Fill(double) 按 dtype 取整，复用常量张量与逐次 Fill 位级一致。
    if (!layer_scalar_scale_ || layer_scalar_scale_->shape() != hidden->shape()
        || layer_scalar_scale_->dtype() != hidden->dtype()) {
        layer_scalar_scale_ = infinilm::runtime::Tensor::empty(runtime, hidden->shape(), hidden->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            layer_scalar_scale_, layer_scalar_value_, layer_scalar_scale_);
    }
    auto scaled = infinilm::runtime::Tensor::empty(runtime, hidden->shape(), hidden->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        hidden, layer_scalar_scale_, scaled);
    INFINILM_TRACE_OP(Mul, scaled);
    return scaled;
}

} // namespace infinilm::models::gemma4_unified
