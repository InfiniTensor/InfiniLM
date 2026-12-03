#include "gemma4_mlp.hpp"

#include "gemma4_config.hpp"
#include "../../execution/submit.hpp"
#include "../../models/models_registry.hpp"
#include <base/gelu.h>   // infini::ops::Gelu (not in generated instantiations header)
#include <base/mul.h>
#include <string>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <infini/rt.h>

namespace infinilm::models::gemma4_unified {

Gemma4MLP::Gemma4MLP(infinilm::runtime::Runtime &runtime,
                     std::shared_ptr<config::ModelConfig> model_config,
                     size_t /*layer_idx*/,
                     const engine::distributed::RankInfo &rank_info,
                     backends::AttentionBackend /*attention_backend*/,
                     const layers::moe::EPConfig & /*ep_config*/) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    Gemma4TextConfig cfg(model_config);
    hidden_size_ = cfg.hidden_size();
    intermediate_size_ = cfg.intermediate_size();
    const auto dtype = model_config->get_dtype();
    auto quantization = model_config->get_quantization_method();

    // Use the framework's fused gate/up projection: it accepts explicit source
    // names ("gate_proj"/"up_proj") through register_fn, which keeps the
    // checkpoint key names intact -- exactly what the real 677-key file needs.
    auto register_fn = [this](const std::string &n, infinilm::weights::Weight w) {
        this->bind_weight(n, std::move(w));
    };
    gate_up_proj_ = std::make_shared<infinilm::layers::linear::GateUpParallelLinear>(
        runtime, hidden_size_, intermediate_size_,
        "gate_proj", "up_proj", register_fn, quantization, false, dtype, rank_info);
    down_proj_ = this->bind_child(
        "down_proj",
        std::make_shared<infinilm::layers::linear::RowParallelLinear>(
            runtime, intermediate_size_, hidden_size_, quantization, false, dtype,
            rank_info.tp_rank, rank_info.tp_size, rank_info.comm));
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
}

infinilm::runtime::Tensor Gemma4MLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto x = hidden_states;
    auto gate_up = gate_up_proj_->forward(runtime, x);
    auto shape = gate_up->shape();
    if (shape.empty() || shape.back() % 2 != 0) {
        throw std::runtime_error("Gemma4MLP: packed gate/up width must be even");
    }
    shape.back() /= 2;

    // Split the fused [gate|up] tensor by narrowing the last dimension.
    auto gate = gate_up->narrow({{shape.size() - 1, 0, shape.back()}});
    auto up = gate_up->narrow({{shape.size() - 1, shape.back(), shape.back()}});

    // gelu_pytorch_tanh == infini::ops::Gelu(approximate="tanh").
    // The installed CPU InfiniOps build instantiates only a small op set and
    // omits Gelu; INFINI_OPS_HAS_GELU is defined by the build that includes
    // `gelu` in INFINI_OPS_OPS. Without it we fail loudly rather than silently
    // substituting a different activation (which would break HF alignment).
    auto activated = infinilm::runtime::Tensor::empty(runtime, shape, gate_up->dtype());
#if defined(INFINI_OPS_HAS_GELU) && !defined(GEMMA4_MLP_GELU_HOST)
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        gate, std::string{"tanh"}, activated);
#elif defined(GEMMA4_MLP_GELU_HOST)
    {
        // Model-side adaptation for MetaX C500 / MACA 3.3: the native Gelu
        // provider does not write back to the output tensor correctly and the
        // ATen provider is unavailable there. Compute gelu_pytorch_tanh
        // exactly in host f32 (same pattern as multimodal_rmsnorm_sf), then
        // write bf16 bits back. This is numerically equivalent to
        // torch.nn.functional.gelu(approximate="tanh") at bf16 precision.
        // This branch is OFF by default; the production path above is unchanged.
        runtime.syncStream();
        size_t n = gate->numel();
        std::vector<uint16_t> in_bits(n), out_bits(n);
        runtime.memcpyD2H(in_bits.data(), gate->data(), n * 2);
        constexpr float kSqrt2OverPi = 0.7978845608028654f;
        constexpr float kCoef = 0.044715f;
        for (size_t i = 0; i < n; ++i) {
            float x = infini::rt::BFloat16{in_bits[i]}.ToFloat();
            float c = kSqrt2OverPi * (x + kCoef * x * x * x);
            float y = 0.5f * x * (1.0f + std::tanh(c));
            out_bits[i] = infini::rt::BFloat16::FromFloat(y).bits;
        }
        runtime.memcpyH2D(activated->data(), out_bits.data(), n * 2, true);
    }
#else
    throw std::runtime_error(
        "Gemma4MLP: InfiniOps build lacks Gelu. Rebuild InfiniOps with "
        "INFINI_OPS_OPS including 'gelu' and compile with -DINFINI_OPS_HAS_GELU");
#endif

    auto product = infinilm::runtime::Tensor::empty(runtime, shape, gate_up->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        activated, up, product);

    return down_proj_->forward(runtime, product);
}

} // namespace infinilm::models::gemma4_unified
