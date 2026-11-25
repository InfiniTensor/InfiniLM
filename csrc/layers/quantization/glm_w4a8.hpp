#pragma once
#include "base_quantization.hpp"

namespace infinilm::quantization {

class GlmW4A8Runtime;

// Loader-side GLM W4A8 quantization. Checkpoint weight layout is int8
// [out, in/2]: two 4-bit weights packed per byte along K (vendor int4pack8 v2
// "TN"), with a per-out-channel fp32 scale [out, 1].
class GlmW4A8 : public BaseQuantization {
public:
    explicit GlmW4A8(const nlohmann::json &quant_config)
        : BaseQuantization(quant_config) {}

    QuantScheme get_quant_scheme() const override { return QuantScheme::GLM_W4A8; }

    std::vector<ParamDescriptor> get_param_layout(
        size_t in_features, size_t out_features,
        int split_dim, int tp_rank, int tp_size,
        int tp_num_heads,
        const infinilm::runtime::DataType &dtype,
        bool bias) const override;

    int get_fused_split_dim() const override { return 0; }

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const ParamsMap &params,
        const infinilm::runtime::Tensor &input,
        bool has_bias,
        float alpha = 1.0f) const override;

    std::vector<SplitParam> split_params(
        const std::unordered_map<std::string, infinilm::weights::Weight> &params,
        const std::vector<SplitInfo> &splits,
        int narrow_dim,
        int tp_rank, int tp_size, int tp_num_heads) const override;

    std::shared_ptr<BaseQuantization> process_weights_after_loading(
        infinilm::runtime::Runtime &runtime, ParamsMap &params, bool pre_transpose, int split_dim = -1) const override;
};

// Runtime layout consumed by `scaled_mm_w4a8` (`trans_weight = false`): the
// checkpoint [out, in/2] "TN" packing is unpacked and re-packed as the vendor
// "NN" layout [in, out/2]. The kernel multiplies int4 values by 18 internally.
class GlmW4A8Runtime : public BaseQuantization {
public:
    explicit GlmW4A8Runtime(const nlohmann::json &quant_config)
        : BaseQuantization(quant_config) {}

    QuantScheme get_quant_scheme() const override { return QuantScheme::GLM_W4A8_RUNTIME; }

    std::vector<ParamDescriptor> get_param_layout(
        size_t in_features, size_t out_features,
        int split_dim, int tp_rank, int tp_size,
        int tp_num_heads,
        const infinilm::runtime::DataType &dtype,
        bool bias) const override;

    int get_fused_split_dim() const override { return 1; }
    size_t get_logical_dim_size(size_t raw_size) const override { return raw_size * 2; }

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const ParamsMap &params,
        const infinilm::runtime::Tensor &input,
        bool has_bias,
        float alpha = 1.0f) const override;

    std::vector<SplitParam> split_params(
        const std::unordered_map<std::string, infinilm::weights::Weight> &params,
        const std::vector<SplitInfo> &splits,
        int narrow_dim,
        int tp_rank, int tp_size, int tp_num_heads) const override;
};

} // namespace infinilm::quantization
