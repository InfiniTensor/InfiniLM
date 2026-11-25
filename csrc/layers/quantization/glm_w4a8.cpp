#include "glm_w4a8.hpp"
#include "runtime/runtime.hpp"
#include "execution/submit.hpp"
#include <base/per_token_quant_int8.h>
#include <base/scaled_mm_w4a8.h>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <vector>

namespace infinilm::quantization {
namespace {

infinilm::runtime::Tensor repack_tn_to_nn_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &packed) {
    // Checkpoint "TN" [out, in/2]: within each 32-element K block, byte j
    // holds K[16*j'] ... see vendor `_pack_signed_int4`; unpack to logical
    // int4, then pack as "NN" [in, out/2] with the 32-element block along the
    // output dimension. Done on host: this is a one-time weight transform.
    if (packed->ndim() != 2 || packed->dtype() != infinilm::runtime::DataType::kInt8) {
        throw std::runtime_error("GlmW4A8 expects int8 weight [out, in/2]");
    }
    const size_t out_features = packed->size(0);
    const size_t in_half = packed->size(1);
    const size_t in_features = in_half * 2;
    if ((out_features % 32) != 0 || (in_features % 32) != 0) {
        throw std::runtime_error("GlmW4A8 int4pack8 repack requires in/out divisible by 32");
    }
    auto src_cpu = packed->to(runtime, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu})->contiguous(runtime);
    auto dst_cpu = infinilm::runtime::Tensor::empty({in_features, out_features / 2}, infinilm::runtime::DataType::kInt8, infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
    const auto *src = reinterpret_cast<const std::int8_t *>(src_cpu->data());
    auto *dst = reinterpret_cast<std::int8_t *>(dst_cpu->data());

    // logical int4 value (two's complement nibble, x18 is applied by the kernel)
    std::vector<std::int8_t> w(out_features * in_features);
    for (size_t o = 0; o < out_features; ++o) {
        for (size_t kb = 0; kb < in_half; ++kb) {
            const std::uint8_t b = static_cast<std::uint8_t>(src[o * in_half + kb]);
            const std::int8_t lo = static_cast<std::int8_t>((b & 0x0F) >= 8 ? (b & 0x0F) - 16 : (b & 0x0F));
            const std::int8_t hi = static_cast<std::int8_t>(((b >> 4) & 0x0F) >= 8 ? ((b >> 4) & 0x0F) - 16 : ((b >> 4) & 0x0F));
            // TN block layout: within each 32-wide K block, byte j < 16 holds
            // K[j] (low) and K[j+16] (high).
            const size_t block = kb / 16;
            const size_t j = kb % 16;
            w[o * in_features + block * 32 + j] = lo;
            w[o * in_features + block * 32 + j + 16] = hi;
        }
    }
    // NN pack: transpose to [in, out], then within each 32-wide out block,
    // byte j holds out[j] (low) and out[j+16] (high), two's complement.
    for (size_t k = 0; k < in_features; ++k) {
        for (size_t ob = 0; ob < out_features / 32; ++ob) {
            for (size_t j = 0; j < 16; ++j) {
                const std::int8_t lo = w[(ob * 32 + j) * in_features + k];
                const std::int8_t hi = w[(ob * 32 + j + 16) * in_features + k];
                dst[k * (out_features / 2) + ob * 16 + j] =
                    static_cast<std::int8_t>((lo & 0x0F) | ((hi & 0x0F) << 4));
            }
        }
    }
    (void)runtime;
    return dst_cpu->to(packed->device());
}

infinilm::runtime::Tensor normalize_scale_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &scale, size_t out_features) {
    if (scale->dtype() != infinilm::runtime::DataType::kFloat32) {
        throw std::runtime_error("GlmW4A8 expects float32 weight_scale");
    }
    if (scale->ndim() == 2 && scale->size(0) == out_features && scale->size(1) == 1) {
        return scale->is_contiguous() ? scale : scale->contiguous(runtime);
    }
    if (scale->ndim() == 2 && scale->size(0) == 1 && scale->size(1) == out_features) {
        return scale->view({out_features, 1})->contiguous(runtime);
    }
    throw std::runtime_error("GlmW4A8 expects weight_scale shape [out,1] or [1,out]");
}

} // namespace

std::vector<ParamDescriptor> GlmW4A8::get_param_layout(
    size_t in_features, size_t out_features,
    int split_dim, int tp_rank, int tp_size,
    int /*tp_num_heads*/,
    const infinilm::runtime::DataType &dtype,
    bool bias) const {
    if ((in_features % 2) != 0) {
        throw std::runtime_error("GlmW4A8 requires even in_features");
    }
    std::vector<ParamDescriptor> descs;
    descs.push_back({"weight", {out_features, in_features / 2}, infinilm::runtime::DataType::kInt8, split_dim, tp_rank, tp_size});
    const int scale_split_dim = (split_dim == 0) ? 0 : -1;
    descs.push_back({"weight_scale", {out_features, 1}, infinilm::runtime::DataType::kFloat32, scale_split_dim, scale_split_dim == 0 ? tp_rank : 0, scale_split_dim == 0 ? tp_size : 1});
    if (bias) {
        descs.push_back({"bias", {out_features}, dtype, -1, 0, 1});
    }
    return descs;
}

infinilm::runtime::Tensor GlmW4A8::forward(
    infinilm::runtime::Runtime &,
    const ParamsMap &,
    const infinilm::runtime::Tensor &,
    bool,
    float) const {
    throw std::runtime_error("GlmW4A8 must be converted to runtime layout after loading before forward");
}

std::vector<SplitParam> GlmW4A8::split_params(
    const std::unordered_map<std::string, infinilm::weights::Weight> &params,
    const std::vector<SplitInfo> &splits,
    int /*narrow_dim*/,
    int tp_rank, int tp_size, int tp_num_heads) const {
    std::vector<SplitParam> result;
    auto w_it = params.find("weight");
    auto s_it = params.find("weight_scale");
    auto b_it = params.find("bias");
    for (const auto &s : splits) {
        result.push_back({s.prefix + ".weight",
                          infinilm::weights::Weight(w_it->second->narrow({{0, s.start, s.size}}), 0, tp_rank, tp_size, s.num_shards)});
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

std::shared_ptr<BaseQuantization> GlmW4A8::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, ParamsMap &params, bool /*pre_transpose*/, int /*split_dim*/) const {
    auto weight = params.at("weight");
    const size_t out_features = weight->size(0);
    params["weight"] = repack_tn_to_nn_(runtime, weight);
    params["weight_scale"] = normalize_scale_(runtime, params.at("weight_scale"), out_features);
    return std::make_shared<GlmW4A8Runtime>(get_config());
}

std::vector<ParamDescriptor> GlmW4A8Runtime::get_param_layout(
    size_t in_features, size_t out_features,
    int split_dim, int tp_rank, int tp_size,
    int /*tp_num_heads*/,
    const infinilm::runtime::DataType &dtype,
    bool bias) const {
    if ((out_features % 2) != 0) {
        throw std::runtime_error("GlmW4A8Runtime requires even out_features");
    }
    std::vector<ParamDescriptor> descs;
    const int weight_split_dim = split_dim >= 0 ? (1 - split_dim) : -1;
    descs.push_back({"weight", {in_features, out_features / 2}, infinilm::runtime::DataType::kInt8, weight_split_dim, tp_rank, tp_size});
    const int scale_split_dim = (split_dim == 0) ? 0 : -1;
    descs.push_back({"weight_scale", {out_features, 1}, infinilm::runtime::DataType::kFloat32, scale_split_dim, scale_split_dim == 0 ? tp_rank : 0, scale_split_dim == 0 ? tp_size : 1});
    if (bias) {
        descs.push_back({"bias", {out_features}, dtype, -1, 0, 1});
    }
    return descs;
}

infinilm::runtime::Tensor GlmW4A8Runtime::forward(
    infinilm::runtime::Runtime &runtime,
    const ParamsMap &params,
    const infinilm::runtime::Tensor &input,
    bool has_bias,
    float alpha) const {
    auto weight = params.at("weight");
    auto weight_scale = params.at("weight_scale");
    if (weight->ndim() != 2 || weight->dtype() != infinilm::runtime::DataType::kInt8) {
        throw std::runtime_error("GlmW4A8Runtime expects int8 runtime weight [in, out/2]");
    }
    const size_t in_features = weight->size(0);
    const size_t out_features = weight->size(1) * 2;
    if (weight_scale->ndim() != 2 || weight_scale->size(0) != out_features || weight_scale->size(1) != 1) {
        throw std::runtime_error("GlmW4A8Runtime expects weight_scale [out, 1]");
    }
    std::optional<infinilm::runtime::Tensor> bias_opt;
    if (has_bias) {
        bias_opt = params.at("bias");
    }
    (void)alpha; // alpha folding for the packed-int4 path is applied by the caller.

    auto x = input->is_contiguous() ? input : input->contiguous(runtime);
    if (x->size(x->ndim() - 1) != in_features) {
        throw std::runtime_error("GlmW4A8Runtime input hidden size mismatch");
    }
    const auto original_shape = x->shape();
    size_t m = 1;
    for (size_t i = 0; i + 1 < original_shape.size(); ++i) {
        m *= original_shape[i];
    }
    auto x2d = (x->ndim() == 2) ? x : x->view({m, in_features});

    auto x_i8 = infinilm::runtime::Tensor::empty(runtime, {m, in_features}, infinilm::runtime::DataType::kInt8);
    auto x_scale = infinilm::runtime::Tensor::empty(runtime, {m, 1}, infinilm::runtime::DataType::kFloat32);
    infinilm::execution::submit<infini::ops::PerTokenQuantInt8>(
        runtime, infini::ops::PerTokenQuantInt8::DefaultConfig(runtime.device().type()),
        x2d, x_i8, x_scale);

    auto out2d = infinilm::runtime::Tensor::empty(runtime, {m, out_features}, x->dtype());
    infinilm::execution::submit<infini::ops::ScaledMmW4a8>(
        runtime, infini::ops::ScaledMmW4a8::DefaultConfig(runtime.device().type()),
        x_i8, weight, x_scale, weight_scale, bias_opt, false, out2d);
    INFINILM_TRACE_OP(ScaledMmW4a8, out2d);

    if (original_shape.size() == 2) {
        return out2d;
    }
    auto out_shape = original_shape;
    out_shape.back() = out_features;
    return out2d->view(out_shape);
}

std::vector<SplitParam> GlmW4A8Runtime::split_params(
    const std::unordered_map<std::string, infinilm::weights::Weight> &params,
    const std::vector<SplitInfo> &splits,
    int /*narrow_dim*/,
    int tp_rank, int tp_size, int tp_num_heads) const {
    std::vector<SplitParam> result;
    auto w_it = params.find("weight");
    auto s_it = params.find("weight_scale");
    auto b_it = params.find("bias");
    for (const auto &s : splits) {
        // Runtime weight is packed along dim1: narrow the logical out range.
        result.push_back({s.prefix + ".weight",
                          infinilm::weights::Weight(w_it->second->narrow({{1, s.start / 2, s.size / 2}}), 1, tp_rank, tp_size, s.num_shards)});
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

} // namespace infinilm::quantization
