#include "glm_w8a8.hpp"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include <base/mul.h>
#include <base/per_token_quant_int8.h>
#include <base/scaled_mm_w8a8.h>
#include <cmath>
#include <cstdlib>
#include <stdexcept>

namespace infinilm::quantization {

namespace {
// Tunable: the linked cuinfer provider (16) picks a slow GemvImpl path for large-N
// decode shapes; INFINILM_GLM_W8A8_SLOT selects another ScaledMmW8a8 implementation.
size_t ScaledMmSlot() {
    static const size_t slot = [] {
        const char *raw = std::getenv("INFINILM_GLM_W8A8_SLOT");
        return raw ? static_cast<size_t>(std::atoi(raw)) : 16;
    }();
    return slot;
}
} // namespace

std::vector<ParamDescriptor> GlmW8A8::get_param_layout(
    size_t in_features, size_t out_features,
    int split_dim, int tp_rank, int tp_size,
    int /*tp_num_heads*/,
    const infinilm::runtime::DataType &dtype,
    bool bias) const {
    std::vector<ParamDescriptor> descs;
    // Checkpoint layout: output dimension is dim0 for both weight and scale.
    descs.push_back({"weight", {out_features, in_features}, infinilm::runtime::DataType::kInt8, split_dim, tp_rank, tp_size});
    const int scale_split_dim = (split_dim == 0) ? 0 : -1;
    descs.push_back({"weight_scale", {out_features, 1}, infinilm::runtime::DataType::kFloat32, scale_split_dim, scale_split_dim == 0 ? tp_rank : 0, scale_split_dim == 0 ? tp_size : 1});
    if (bias) {
        descs.push_back({"bias", {out_features}, dtype, -1, 0, 1});
    }
    return descs;
}

std::vector<SplitParam> GlmW8A8::split_params(
    const std::unordered_map<std::string, infinilm::weights::Weight> &params,
    const std::vector<SplitInfo> &splits,
    int /*narrow_dim*/,
    int tp_rank, int tp_size, int tp_num_heads) const {
    std::vector<SplitParam> result;
    auto w_it = params.find("weight");
    auto s_it = params.find("weight_scale");
    auto b_it = params.find("bias");
    const size_t total_out = s_it->second->size(0);
    const size_t weight_out_dim = (w_it->second->size(0) != total_out && w_it->second->size(1) == total_out) ? 1 : 0;
    for (const auto &s : splits) {
        result.push_back({s.prefix + ".weight",
                          infinilm::weights::Weight(w_it->second->narrow({{weight_out_dim, s.start, s.size}}),
                                                    static_cast<int>(weight_out_dim), tp_rank, tp_size, s.num_shards)});
        result.push_back({s.prefix + ".weight_scale",
                          infinilm::weights::Weight(s_it->second->narrow({{0, s.start, s.size}}), 0, tp_rank, tp_size, s.num_shards)});
        if (b_it != params.end()) {
            result.push_back({s.prefix + ".bias",
                              infinilm::weights::Weight(b_it->second->narrow({{0, s.start, s.size}}), 0, tp_rank, tp_size, s.num_shards)});
        }
    }
    (void)tp_num_heads;
    return result;
}

std::shared_ptr<BaseQuantization> GlmW8A8::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, ParamsMap &params, bool /*pre_transpose*/, int /*split_dim*/) const {
    auto weight = params.at("weight");
    if (weight->ndim() != 2) {
        throw std::runtime_error("GlmW8A8 expects 2D weight for transposition");
    }
    auto transposed = weight->permute({1, 0})->contiguous(runtime);
    params["weight"] = transposed;
    return std::make_shared<GlmW8A8>(get_config());
}

infinilm::runtime::Tensor GlmW8A8::forward(
    infinilm::runtime::Runtime &runtime,
    const ParamsMap &params,
    const infinilm::runtime::Tensor &input,
    bool has_bias,
    float alpha) const {
    auto weight = params.at("weight");
    auto weight_scale = params.at("weight_scale");
    // vLLM/cuinfer runtime layout: row-major [in, out] with trans_weight=false.
    constexpr bool trans_weight = false;
    if (weight->ndim() != 2 || weight->dtype() != infinilm::runtime::DataType::kInt8) {
        throw std::runtime_error("GlmW8A8 expects int8 weight [in, out]");
    }
    const size_t in_features = weight->size(0);
    const size_t out_features = weight->size(1);
    if (weight_scale->ndim() != 2 || weight_scale->size(0) != out_features || weight_scale->size(1) != 1) {
        throw std::runtime_error("GlmW8A8 expects weight_scale [out, 1]");
    }
    std::optional<infinilm::runtime::Tensor> bias_opt;
    if (has_bias) {
        bias_opt = params.at("bias");
    }
    auto effective_scale = weight_scale;
    if (std::fabs(alpha - 1.0f) > 1e-7f) {
        // Fold alpha into the per-channel weight scale: scale' = scale * alpha.
        auto alpha_t = infinilm::runtime::Tensor::empty(runtime, {1}, infinilm::runtime::DataType::kFloat32);
        runtime.memcpyH2D(alpha_t->data(), &alpha, sizeof(float), false);
        effective_scale = infinilm::runtime::Tensor::empty(runtime, weight_scale->shape(), infinilm::runtime::DataType::kFloat32);
        infinilm::execution::submit<infini::ops::Mul>(
            runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
            weight_scale, alpha_t, effective_scale);
    }

    auto x = input->is_contiguous() ? input : input->contiguous(runtime);
    if (x->size(x->ndim() - 1) != in_features) {
        throw std::runtime_error("GlmW8A8 input hidden size mismatch");
    }
    const auto original_shape = x->shape();
    size_t m = 1;
    for (size_t i = 0; i + 1 < original_shape.size(); ++i) {
        m *= original_shape[i];
    }
    auto x2d = (x->ndim() == 2) ? x : x->view({m, in_features});

    auto x_i8 = infinilm::runtime::Tensor::empty(runtime, {m, in_features}, infinilm::runtime::DataType::kInt8);
    auto x_scale = infinilm::runtime::Tensor::empty(runtime, {m, 1}, infinilm::runtime::DataType::kFloat32);
    auto quant_config = infini::ops::PerTokenQuantInt8::DefaultConfig(runtime.device().type());
    quant_config.set_implementation_index(16);
    infinilm::execution::submit<infini::ops::PerTokenQuantInt8>(
        runtime, quant_config, x2d, x_i8, x_scale);

    auto out2d = infinilm::runtime::Tensor::empty(runtime, {m, out_features}, x->dtype());
    auto scaled_mm_config = infini::ops::ScaledMmW8a8::DefaultConfig(runtime.device().type());
    scaled_mm_config.set_implementation_index(ScaledMmSlot());
    infinilm::execution::submit<infini::ops::ScaledMmW8a8>(
        runtime, scaled_mm_config,
        x_i8, weight, x_scale, effective_scale, bias_opt, trans_weight, out2d);
    INFINILM_TRACE_OP(ScaledMmW8a8, out2d);
    if (original_shape.size() == 2) {
        return out2d;
    }
    auto out_shape = original_shape;
    out_shape.back() = out_features;
    return out2d->view(out_shape);
}

} // namespace infinilm::quantization
