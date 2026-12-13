#include "gemma4_unified_decoder_layer.hpp"

#include <exception>
#include <memory>
#include <stdexcept>
#include <string>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include <base/add.h>
#include <base/fill.h>
#include <base/mul.h>
#include <base/rms_norm.h>

#include "../../execution/submit.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_unified_attention.hpp"
#include "gemma4_unified_fused_ops.hpp"
#include "gemma4_unified_mlp.hpp"
#include "gemma4_unified_rope.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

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

        // The original checkpoint key is the bare "layer_scalar"
        // ([1] scalar).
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
    (void)pre_transpose; // the scalar weight is unaffected by pre_transpose
                         // reordering
    if (!layer_scalar_) {
        throw std::logic_error("gemma4_unified layer_scalar is not bound");
    }
    // The [1] scalar weight is read back to the host once (weight
    // preprocessing, not a runtime tensor compute path).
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

// ===== B2.8 (pre-registered 2026-12-11): cross-layer 4-into-1 chained
// interface =====
infinilm::runtime::Tensor Gemma4DecoderLayer::input_norm_weight() const {
    return input_layernorm_->weight();
}

float Gemma4DecoderLayer::rounded_layer_scalar(const infinilm::runtime::Tensor &like) const {
    float value = static_cast<float>(layer_scalar_value_);
    if (like->dtype() == infinilm::runtime::DataType::kBFloat16) {
        value = ::utils::cast<float, bf16_t>(::utils::cast<bf16_t, float>(value));
    } else if (like->dtype() == infinilm::runtime::DataType::kFloat16) {
        value = ::utils::cast<float, fp16_t>(::utils::cast<fp16_t, float>(value));
    }
    return value;
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4DecoderLayer::run_core(infinilm::runtime::Runtime &runtime,
                             const infinilm::runtime::Tensor &positions,
                             const infinilm::runtime::Tensor &normed_input,
                             const infinilm::runtime::Tensor &residual,
                             infinilm::global_state::ForwardContext &forward_context) const {
    auto hidden = self_attn_->forward(positions, normed_input, forward_context);

    infinilm::runtime::Tensor fused_sum;
    infinilm::runtime::Tensor fused_norm;
#if defined(INFINI_OPS_HAS_RMS_NORM_ADD_RMS_NORM)
    if (gemma_fused_ops_enabled(runtime)) {
        fused_sum = infinilm::runtime::Tensor::empty(runtime, hidden->shape(), hidden->dtype());
        fused_norm = infinilm::runtime::Tensor::empty(runtime, hidden->shape(), hidden->dtype());
        infinilm::execution::submit<infini::ops::RmsNormAddRmsNorm>(
            runtime, infini::ops::RmsNormAddRmsNorm::DefaultConfig(runtime.device().type()),
            hidden, residual, post_attention_layernorm_->weight(),
            pre_feedforward_layernorm_->weight(),
            static_cast<float>(post_attention_layernorm_->eps()), fused_sum, fused_norm);
        INFINILM_TRACE_OP(RmsNormAddRmsNorm, fused_norm);
    }
#endif
    if (!fused_norm) {
        // Portable fallback: RmsNorm -> Add -> RmsNorm, one launch per stage.
        auto attn_normed = post_attention_layernorm_->forward(runtime, hidden);
        fused_sum = infinilm::runtime::Tensor::empty(runtime, hidden->shape(), hidden->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            attn_normed, residual, fused_sum);
        INFINILM_TRACE_OP(Add, fused_sum);
        fused_norm = pre_feedforward_layernorm_->forward(runtime, fused_sum);
    }

    auto mlp_out = mlp_->forward(runtime, fused_norm);
    return {fused_sum, mlp_out};
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4DecoderLayer::forward_tail_from_core(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &normed_input,
    const infinilm::runtime::Tensor &residual,
    const infinilm::runtime::Tensor &next_input_norm_weight,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto core = run_core(runtime, positions, normed_input, residual, forward_context);
    const float scalar_f = rounded_layer_scalar(core.second);
    infinilm::runtime::Tensor scaled;
    infinilm::runtime::Tensor next_normed;
#if defined(INFINI_OPS_HAS_RMS_NORM_ADD_SCALE_RMS_NORM)
    if (gemma_fused_ops_enabled(runtime)) {
        scaled = infinilm::runtime::Tensor::empty(runtime, core.second->shape(), core.second->dtype());
        next_normed = infinilm::runtime::Tensor::empty(runtime, core.second->shape(), core.second->dtype());
        infinilm::execution::submit<infini::ops::RmsNormAddScaleRmsNorm>(
            runtime, infini::ops::RmsNormAddScaleRmsNorm::DefaultConfig(runtime.device().type()),
            core.second, core.first, post_feedforward_layernorm_->weight(),
            next_input_norm_weight,
            static_cast<float>(post_feedforward_layernorm_->eps()), scalar_f, scaled,
            next_normed);
        INFINILM_TRACE_OP(RmsNormAddScaleRmsNorm, next_normed);
    }
#endif
    if (!scaled) {
        // Portable fallback: RmsNorm -> Add -> Mul(scalar) -> RmsNorm. The
        // scalar multiply uses a full-shape constant tensor (the same
        // dtype-rounded constant the fused path receives), which every
        // backend's tensor-form Mul implements.
        auto ff_normed = post_feedforward_layernorm_->forward(runtime, core.second);
        auto sum = infinilm::runtime::Tensor::empty(runtime, core.second->shape(), core.second->dtype());
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            ff_normed, core.first, sum);
        INFINILM_TRACE_OP(Add, sum);
        // P1-C cache, shared with the portable fallback: the dtype-rounded
        // scalar is a host constant, so its constant tensor is materialised
        // once per shape (numerics identical to a per-call Fill).
        if (!layer_scalar_scale_ || layer_scalar_scale_->shape() != sum->shape()
            || layer_scalar_scale_->dtype() != sum->dtype()) {
            layer_scalar_scale_ = infinilm::runtime::Tensor::empty(runtime, sum->shape(), sum->dtype());
            infinilm::execution::submit<infini::ops::Fill>(
                runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
                layer_scalar_scale_, static_cast<double>(scalar_f), layer_scalar_scale_);
        }
        scaled = infinilm::runtime::Tensor::empty(runtime, sum->shape(), sum->dtype());
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            sum, layer_scalar_scale_, scaled);
        INFINILM_TRACE_OP(Mul, scaled);
        next_normed = infinilm::runtime::Tensor::empty(runtime, sum->shape(), sum->dtype());
        infinilm::execution::submit<infini::ops::RmsNorm>(
            runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
            scaled, next_input_norm_weight,
            static_cast<float>(post_feedforward_layernorm_->eps()), next_normed);
        INFINILM_TRACE_OP(RMSNorm, next_normed);
    }
    return {scaled, next_normed};
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4DecoderLayer::forward_first(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &next_input_norm_weight,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    auto normed = input_layernorm_->forward(runtime, hidden_states);
    return forward_tail_from_core(runtime, positions, normed, hidden_states,
                                  next_input_norm_weight, forward_context);
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4DecoderLayer::forward_chained(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &normed_input,
    const infinilm::runtime::Tensor &residual,
    const infinilm::runtime::Tensor &next_input_norm_weight,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    return forward_tail_from_core(runtime, positions, normed_input, residual,
                                  next_input_norm_weight, forward_context);
}

} // namespace infinilm::models::gemma4_unified
