#if defined(INFINILM_V4_BLOCK_FP8)
#include "block_fp8.hpp"

#include "execution/submit.hpp"
#include "runtime/runtime.hpp"

namespace infinilm::quantization {
BlockFp8::BlockFp8(const nlohmann::json &quant_config)
    : BaseQuantization(quant_config) {
    if (quant_config.value("fmt", std::string{}) != "e4m3"
        || quant_config.value("activation_scheme", std::string{}) != "dynamic"
        || quant_config.value("scale_fmt", std::string{}) != "ue8m0"
        || quant_config.at("weight_block_size") != nlohmann::json::array({128, 128})) {
        throw std::invalid_argument("Block FP8 requires E4M3, dynamic UE8M0 activations and 128x128 weight blocks");
    }
}

std::vector<ParamDescriptor> BlockFp8::get_param_layout(
    size_t in_features, size_t out_features, int split_dim,
    int tp_rank, int tp_size, int /*tp_num_heads*/,
    const infinilm::runtime::DataType &dtype, bool bias) const {
    if (dtype != infinilm::runtime::DataType::kBFloat16
        || in_features % 128 || out_features % 128) {
        throw std::invalid_argument("Block FP8 requires BF16 activations and block-aligned dimensions");
    }
    const bool sharded = split_dim >= 0;
    const int axis = sharded ? split_dim : 0;
    const int rank = sharded ? tp_rank : 0, size = sharded ? tp_size : 1;
    std::vector<ParamDescriptor> result{
        {"weight", {out_features, in_features}, infinilm::runtime::DataType::kUInt8, axis, rank, size},
        {"scale", {out_features / 128, in_features / 128}, infinilm::runtime::DataType::kFloat32, axis, rank, size}};
    if (bias) {
        const bool column = split_dim == 0;
        result.push_back({"bias", {out_features}, dtype, 0, column ? tp_rank : 0, column ? tp_size : 1});
    }
    return result;
}

infinilm::runtime::Tensor BlockFp8::forward(
    infinilm::runtime::Runtime &runtime, const ParamsMap &params,
    const infinilm::runtime::Tensor &input, bool has_bias, float alpha) const {
    runtime.assertOwnerThread();
    const auto weight = params.at("weight");
    if (input->dtype() != infinilm::runtime::DataType::kBFloat16
        || input->ndim() == 0 || input->shape().back() != weight->size(1)) {
        throw std::invalid_argument("Block FP8 input and weight geometry differ");
    }
    auto x = input->contiguous(runtime);
    const auto rows = x->numel() / weight->size(1), columns = weight->size(0);
    auto shape = x->shape();
    shape.back() = columns;
    auto output = infinilm::runtime::Tensor::empty(runtime, shape, x->dtype());
    auto packed = infinilm::runtime::Tensor::empty(runtime, {rows, weight->size(1)}, infinilm::runtime::DataType::kUInt8);
    auto input_scale = infinilm::runtime::Tensor::empty(runtime, {rows, weight->size(1) / 128}, infinilm::runtime::DataType::kFloat32);
    auto weight_scale = params.at("scale");
    const auto device = runtime.device().type();
    if (alpha != 1.0f) {
        weight_scale = infinilm::runtime::Tensor::empty(runtime, weight_scale->shape(), weight_scale->dtype());
        execution::submit<infini::ops::Mul>(runtime, infini::ops::Mul::DefaultConfig(device),
                                            params.at("scale"), static_cast<double>(alpha), weight_scale);
    }
    execution::submit<infini::ops::BlockQuant>(runtime, infini::ops::BlockQuant::DefaultConfig(device),
                                               x->view({rows, weight->size(1)}), int64_t{128}, packed, input_scale);
    execution::submit<infini::ops::Fp8Gemm>(runtime, infini::ops::Fp8Gemm::DefaultConfig(device),
                                            packed, weight, input_scale, weight_scale, output->view({rows, columns}));
    if (has_bias) {
        execution::submit<infini::ops::Add>(runtime, infini::ops::Add::DefaultConfig(device),
                                            output, params.at("bias"), output);
    }
    return output;
}

std::vector<SplitParam> BlockFp8::split_params(
    const std::unordered_map<std::string, infinilm::weights::Weight> &params,
    const std::vector<SplitInfo> &splits, int narrow_dim,
    int tp_rank, int tp_size, int /*tp_num_heads*/) const {
    std::vector<SplitParam> result;
    for (const auto &s : splits) {
        if (s.start % 128 || s.size % 128) {
            throw std::invalid_argument("Block FP8 fused splits must align to 128-element blocks");
        }
        const auto axis = static_cast<size_t>(narrow_dim);
        result.push_back({s.prefix + ".weight", infinilm::weights::Weight(
                                                    params.at("weight")->narrow({{axis, s.start, s.size}}),
                                                    narrow_dim, tp_rank, tp_size, s.num_shards)});
        result.push_back({s.prefix + ".scale", infinilm::weights::Weight(
                                                   params.at("scale")->narrow({{axis, s.start / 128, s.size / 128}}),
                                                   narrow_dim, tp_rank, tp_size, s.num_shards)});
        const auto bias = params.find("bias");
        if (bias != params.end()) {
            result.push_back({s.prefix + ".bias", infinilm::weights::Weight(
                                                      bias->second->narrow({{0, s.start, s.size}}),
                                                      0, tp_rank, tp_size, s.num_shards)});
        }
    }
    return result;
}
} // namespace infinilm::quantization
#endif
