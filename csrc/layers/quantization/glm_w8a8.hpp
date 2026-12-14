#pragma once
#include "base_quantization.hpp"

namespace infinilm::quantization {

// GLM dense/attention W8A8: checkpoint weight is int8 [out, in] with a
// per-out-channel fp32 scale [out, 1]; activations are quantized per token at
// runtime (dynamic int8, symmetric). The provider is the Iluvatar
// `scaled_mm_w8a8` linked operator with `trans_weight = true`.
class GlmW8A8 : public BaseQuantization {
public:
    explicit GlmW8A8(const nlohmann::json &quant_config)
        : BaseQuantization(quant_config) {}

    QuantScheme get_quant_scheme() const override { return QuantScheme::GLM_W8A8; }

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
        infinilm::runtime::Runtime &runtime, ParamsMap &params, bool pre_transpose, int split_dim) const override;
};

} // namespace infinilm::quantization
