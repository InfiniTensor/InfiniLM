#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "gemma4_mm_ops.hpp"
#include "gemma4_vision.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4AudioSubSample : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioSubSample(infinilm::runtime::Runtime &runtime,
                         const Gemma4AudioSpec &spec,
                         const infinilm::runtime::DataType &dtype);

    std::pair<infinilm::runtime::Tensor, std::vector<bool>> forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_features,
        const std::vector<bool> &input_mask) const;

private:
    size_t hidden_size_;
    size_t conv_channels_0_;
    size_t conv_channels_1_;
    double rms_norm_eps_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_linear_;
    infinilm::runtime::Tensor layer0_conv_weight_;
    infinilm::runtime::Tensor layer0_norm_weight_;
    infinilm::runtime::Tensor layer1_conv_weight_;
    infinilm::runtime::Tensor layer1_norm_weight_;
};

class Gemma4AudioFeedForward : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioFeedForward(infinilm::runtime::Runtime &runtime,
                           const Gemma4AudioSpec &spec,
                           const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    double residual_weight_;
    double gradient_clipping_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_1_;
    std::shared_ptr<Gemma4ClippableLinear> ffw_layer_2_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_layer_norm_;
};

class Gemma4AudioAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioAttention(infinilm::runtime::Runtime &runtime,
                         const Gemma4AudioSpec &spec,
                         const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_embed,
        const infinilm::runtime::Tensor &rel_index,
        const infinilm::runtime::Tensor &attn_mask,
        const infinilm::runtime::Tensor &zero_col) const;

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

private:
    size_t num_heads_;
    size_t head_dim_;
    size_t hidden_size_;
    double attention_logit_cap_;
    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> post_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> relative_k_proj_;
    infinilm::runtime::Tensor per_dim_scale_;
    infinilm::runtime::Tensor q_dim_scale_;
    bool q_dim_scale_ready_{false};
    double k_scale_;
    infinilm::runtime::Tensor qkv_weight_;
    mutable infinilm::runtime::Tensor rel_keys_cache_;
    mutable bool rel_keys_ready_{false};
};

class Gemma4AudioLightConv : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLightConv(infinilm::runtime::Runtime &runtime,
                         const Gemma4AudioSpec &spec,
                         const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

private:
    size_t hidden_size_;
    double gradient_clipping_;
    std::shared_ptr<Gemma4ClippableLinear> linear_start_;
    std::shared_ptr<Gemma4ClippableLinear> linear_end_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_layer_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> conv_norm_;
    infinilm::runtime::Tensor depthwise_conv_weight_;
    infinilm::runtime::Tensor causal_pad_zeros_;
};

class Gemma4AudioLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioLayer(infinilm::runtime::Runtime &runtime,
                     const Gemma4AudioSpec &spec,
                     const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &pos_embed,
        const infinilm::runtime::Tensor &rel_index,
        const infinilm::runtime::Tensor &attn_mask,
        const infinilm::runtime::Tensor &zero_col) const;

private:
    double gradient_clipping_;
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward1_;
    std::shared_ptr<Gemma4AudioFeedForward> feed_forward2_;
    std::shared_ptr<Gemma4AudioAttention> self_attn_;
    std::shared_ptr<Gemma4AudioLightConv> lconv1d_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_pre_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_post_attn_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_out_;
};

class Gemma4AudioTower : public infinilm::weights::ModelWeights {
public:
    Gemma4AudioTower(infinilm::runtime::Runtime &runtime,
                     const Gemma4AudioSpec &spec,
                     const infinilm::runtime::DataType &dtype);

    // features: [T, 128] bf16; mask: [T] bf16 with 0/1 entries.
    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &input_features,
        const infinilm::runtime::Tensor &input_mask) const;

private:
    Gemma4AudioSpec spec_;
    std::shared_ptr<Gemma4AudioSubSample> subsample_;
    std::vector<std::shared_ptr<Gemma4AudioLayer>> layers_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> output_proj_;
    infinilm::runtime::Tensor pos_embed_;
    mutable std::vector<bool> cached_mask_;
    mutable infinilm::runtime::Tensor cached_rel_index_;
    mutable infinilm::runtime::Tensor cached_attn_mask_;
    mutable infinilm::runtime::Tensor cached_zero_col_;
    mutable infinilm::runtime::DataType cached_dtype_{infinilm::runtime::DataType::kBFloat16};
};

} // namespace infinilm::models::gemma4
