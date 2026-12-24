#include "gemma4_audio.hpp"
#include "gemma4_vision.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../runtime/custom_types.h"

#include <base/cast.h>
#include <base/clamp.h>
#include <base/conv1d.h>
#include <base/conv2d.h>
#include <base/gemm.h>
#include <base/layer_norm.h>
#include <base/masked_fill.h>
#include <base/sigmoid.h>
#include <base/silu.h>
#include <base/softmax.h>
#include <base/softplus.h>
#include <base/tanh.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>
#include <type_traits>

namespace infinilm::models::gemma4 {
namespace {

using layers::RMSNorm;
using layers::linear::ReplicatedLinear;
using runtime::DataType;
using runtime::Device;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;

constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;
constexpr auto fp32 = DataType::kFloat32;
const std::optional<Tensor> no_tensor;

template <class Op, class = void>
struct HasOperatorFactory : std::false_type {};

template <class Op>
struct HasOperatorFactory<Op, std::void_t<decltype(sizeof(infini::ops::detail::OperatorFactory<Op>))>>
    : std::true_type {};

template <class Op, class... Args>
void run(Runtime &runtime, const Args &...args) {
    if constexpr (HasOperatorFactory<Op>::value) {
        execution::submit<Op>(runtime, device_only, Op::DefaultConfig(runtime.device().type()), args...);
    } else {
        throw std::runtime_error("Gemma 4 audio requires the InfiniOps audio operator profile and patches");
    }
}

template <class Op, class... Args>
Tensor same_shape(Runtime &runtime, const Tensor &input, const Args &...args) {
    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    run<Op>(runtime, input, args..., output);
    return output;
}

Tensor cast(Runtime &runtime, const Tensor &input, DataType dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto output = Tensor::empty(runtime, input->shape(), dtype);
    run<infini::ops::Cast>(runtime, input->contiguous(runtime), output);
    return output;
}

Tensor zeros(Runtime &runtime, const Shape &shape, DataType dtype) {
    auto output = Tensor::empty(runtime, shape, dtype);
    run<infini::ops::Fill>(runtime, output, 0.0, output);
    return output;
}

Tensor scale(Runtime &runtime, const Tensor &input, double factor) {
    auto scalar = Tensor::empty(runtime, {1}, input->dtype());
    run<infini::ops::Fill>(runtime, scalar, factor, scalar);
    return same_shape<infini::ops::Mul>(runtime, input, scalar);
}

Tensor pad_axis(Runtime &runtime, const Tensor &input, size_t axis, size_t left, size_t right) {
    if (left == 0 && right == 0) {
        return input;
    }
    auto shape = input->shape();
    shape[axis] += left + right;
    auto output = zeros(runtime, shape, input->dtype());
    output->narrow({{axis, left, input->size(axis)}})->copy_from(runtime, input);
    return output;
}

Tensor gemm_fp32(Runtime &runtime, const Tensor &a, const Tensor &b, const Shape &shape) {
    auto output = Tensor::empty(runtime, shape, fp32);
    const auto config = infini::ops::GemmConfig{infini::ops::GemmConfig::Fp32Precision::FullFp32};
    execution::submit<infini::ops::Gemm>(runtime, device_only, config, a, b, output);
    return output;
}

double clipping_limit(const AudioConfig &config, DataType dtype) {
    const auto max = dtype == DataType::kFloat16  ? 65504.0
                   : dtype == DataType::kBFloat16 ? 0x1.fep127
                                                  : std::numeric_limits<float>::max();
    return std::min(config.gradient_clipping, max);
}

Tensor clamp(Runtime &runtime, const Tensor &input, double limit) {
    return same_shape<infini::ops::Clamp>(runtime, input, std::optional<double>{-limit},
                                          std::optional<double>{limit});
}

size_t downsample(size_t extent) {
    return extent / 2 + extent % 2;
}

size_t context_size(const AudioConfig &config) {
    return config.attention_chunk_size + (config.attention_context_left - 1) + config.attention_context_right;
}

float round_to_dtype(float value, DataType dtype) {
    switch (dtype) {
    case DataType::kBFloat16:
        return ::utils::cast<float, bf16_t>(::utils::cast<bf16_t, float>(value));
    case DataType::kFloat16:
        return ::utils::cast<float, fp16_t>(::utils::cast<fp16_t, float>(value));
    default:
        return value;
    }
}

Tensor relative_positions(Runtime &runtime, const AudioConfig &config, DataType dtype) {
    const auto half = config.hidden_size / 2;
    const auto radius = context_size(config) / 2;
    const auto increment = static_cast<float>(std::log(10000.0) / std::max(half - 1, size_t{1}));
    const Shape shape{radius + 1, config.hidden_size};
    std::vector<float> values(checked_product(shape[0], shape[1]));
    for (size_t i = 0; i < half; ++i) {
        // HF loads inv_timescales into a buffer in the model dtype and
        // computes sin/cos from the rounded product with the position id.
        const auto frequency = round_to_dtype(std::exp(-static_cast<float>(i) * increment), dtype);
        for (size_t row = 0; row <= radius; ++row) {
            const auto position = round_to_dtype(static_cast<float>(radius - row), dtype);
            const auto angle = round_to_dtype(position * frequency, dtype);
            values[row * config.hidden_size + i] = std::sin(angle);
            values[row * config.hidden_size + half + i] = std::cos(angle);
        }
    }
    // The sinusoid is static model metadata and does not depend on the clip.
    auto table = Tensor::empty_parameter(runtime, shape, fp32);
    runtime.memcpyH2D(table->data(), values.data(), table->nbytes(), false);
    return cast(runtime, table, dtype);
}

Tensor invalid_attention_positions(Runtime &runtime, size_t tokens, const AudioConfig &config) {
    const auto chunk = config.attention_chunk_size;
    const auto past = config.attention_context_left - 1;
    const auto future = config.attention_context_right;
    const auto context = context_size(config);
    const auto blocks = (tokens - 1) / chunk + 1;
    std::vector<uint8_t> mask(checked_product(checked_product(blocks, chunk), context), 1);
    for (size_t block = 0; block < blocks; ++block) {
        for (size_t q = 0; q < chunk && block * chunk + q < tokens; ++q) {
            for (size_t k = 0; k < context; ++k) {
                const auto position = block * chunk + k;
                if (position < past || position - past >= tokens) {
                    continue;
                }
                // Match HF's strict distance comparisons at both window edges.
                const auto query = q + past;
                const bool valid = k <= query ? query - k < past : k - query < future;
                mask[(block * chunk + q) * context + k] = !valid;
            }
        }
    }
    auto output = Tensor::empty(runtime, {blocks, chunk, context}, DataType::kBool);
    runtime.memcpyH2D(output->data(), mask.data(), output->nbytes(), false);
    return output;
}

class SubsampleLayer : public weights::ModelWeights {
public:
    SubsampleLayer(Runtime &runtime, size_t in_channels, size_t out_channels, float eps, DataType dtype)
        : conv_(bind_weight("conv.weight", weights::Weight(runtime, {out_channels, in_channels, 3, 3}, dtype))),
          norm_(bind_weight("norm.weight", weights::Weight(runtime, {out_channels}, dtype))), eps_(eps) {}

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        const std::vector<int64_t> stride{2, 2}, padding{1, 1}, dilation{1, 1};
        const Shape shape{1, conv_->size(0), downsample(input->size(2)), downsample(input->size(3))};
        auto output = Tensor::empty(runtime, shape, input->dtype());
        run<infini::ops::Conv2d>(runtime, input, conv_, no_tensor, stride, padding, dilation, int64_t{1}, output);
        auto nhwc = output->permute({0, 2, 3, 1});
        auto normalized = same_shape<infini::ops::LayerNorm>(runtime, nhwc, norm_, no_tensor, eps_);
        return same_shape<infini::ops::Relu>(runtime, normalized);
    }

private:
    Tensor conv_, norm_;
    float eps_;
};

class AudioFeedForward : public weights::ModelWeights {
public:
    AudioFeedForward(Runtime &runtime, const AudioConfig &config, DataType dtype)
        : clipping_(clipping_limit(config, dtype)), residual_weight_(config.residual_weight) {
        const auto hidden = config.hidden_size;
        // HF uses the RMSNorm default epsilon for the conformer FFNs.
        pre_ = bind_child("pre_layer_norm", std::make_shared<RMSNorm>(runtime, hidden, 1e-6, dtype));
        post_ = bind_child("post_layer_norm", std::make_shared<RMSNorm>(runtime, hidden, 1e-6, dtype));
        up_ = bind_child("ffw_layer_1", std::make_shared<ClippableLinear>(
                                            runtime, hidden, 4 * hidden, dtype, config.use_clipped_linears));
        down_ = bind_child("ffw_layer_2", std::make_shared<ClippableLinear>(
                                              runtime, 4 * hidden, hidden, dtype, config.use_clipped_linears));
    }

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        auto hidden = pre_->forward(runtime, clamp(runtime, input, clipping_));
        hidden = up_->forward(runtime, hidden);
        hidden = down_->forward(runtime, same_shape<infini::ops::Silu>(runtime, hidden));
        hidden = post_->forward(runtime, clamp(runtime, hidden, clipping_));
        auto scaled = scale(runtime, cast(runtime, hidden, fp32), residual_weight_);
        return same_shape<infini::ops::Add>(runtime, cast(runtime, scaled, input->dtype()), input);
    }

private:
    double clipping_, residual_weight_;
    std::shared_ptr<RMSNorm> pre_, post_;
    std::shared_ptr<ClippableLinear> up_, down_;
};

class AudioAttention : public weights::ModelWeights {
public:
    AudioAttention(Runtime &runtime, const AudioConfig &config, DataType dtype)
        : config_(config), softcap_(round_to_dtype(static_cast<float>(config.attention_logit_cap), dtype)) {
        const auto hidden = config.hidden_size;
        const auto projection = [&](const char *name) {
            return bind_child(name, std::make_shared<ClippableLinear>(
                                        runtime, hidden, hidden, dtype, config.use_clipped_linears));
        };
        q_proj_ = projection("q_proj");
        k_proj_ = projection("k_proj");
        v_proj_ = projection("v_proj");
        post_ = projection("post");
        relative_k_proj_ = bind_child("relative_k_proj", std::make_shared<ReplicatedLinear>(
                                                             runtime, hidden, hidden, false, dtype));
        per_dim_scale_ = bind_weight("per_dim_scale",
                                     weights::Weight(runtime, {hidden / config.num_attention_heads}, dtype));
    }

    void process_weights_after_loading(Runtime &runtime, bool) override {
        // Softplus rounds in the checkpoint dtype before HF multiplies the FP32 query.
        per_dim_softplus_ = cast(runtime,
                                 same_shape<infini::ops::Softplus>(runtime, per_dim_scale_, 1.0, 20.0), fp32);
    }

    Tensor forward(Runtime &runtime, const Tensor &input, const Tensor &positions, const Tensor &mask) const {
        const auto tokens = input->size(0);
        const auto heads = config_.num_attention_heads;
        const auto dim = config_.hidden_size / heads;
        const auto chunk = config_.attention_chunk_size;
        const auto past = config_.attention_context_left - 1;
        const auto context = context_size(config_);
        const auto blocks = mask->size(0);
        const auto padded_tokens = blocks * chunk;
        const Shape projected{tokens, heads, dim};

        auto q = cast(runtime, q_proj_->forward(runtime, input), fp32)->view(projected);
        auto k = cast(runtime, k_proj_->forward(runtime, input), fp32)->view(projected);
        auto v = cast(runtime, v_proj_->forward(runtime, input), fp32)->view(projected);
        q = scale(runtime, q, 1.0 / (std::sqrt(dim) * std::log(2.0)));
        q = same_shape<infini::ops::Mul>(runtime, q, per_dim_softplus_);
        k = scale(runtime, k, std::log1p(std::exp(1.0)) / std::log(2.0));

        auto queries = pad_axis(runtime, q, 0, 0, padded_tokens - tokens)
                           ->view({blocks, chunk, heads, dim})
                           ->permute({2, 0, 1, 3})
                           ->contiguous(runtime);
        const auto contexts = [&](const Tensor &states) {
            auto padded = pad_axis(runtime, states, 0, past,
                                   padded_tokens - tokens + config_.attention_context_right);
            const auto &strides = padded->strides();
            return padded->as_strided({blocks, context, heads, dim},
                                      {static_cast<runtime::Stride>(chunk) * strides[0],
                                       strides[0], strides[1], strides[2]})
                ->permute({2, 0, 1, 3})
                ->contiguous(runtime)
                ->view({heads * blocks, context, dim});
        };
        auto keys = contexts(k);
        auto values = contexts(v);
        auto content_scores = gemm_fp32(runtime, queries->view({heads * blocks, chunk, dim}),
                                        keys->permute({0, 2, 1}), {heads * blocks, chunk, context})
                                  ->view({heads, blocks, chunk, context});

        const auto position_count = positions->size(0);
        auto position_input = positions;
        auto relative_keys = cast(runtime, relative_k_proj_->forward(runtime, position_input), fp32)
                                 ->view({position_count, heads, dim})
                                 ->permute({1, 0, 2})
                                 ->contiguous(runtime);
        auto relative_scores = gemm_fp32(runtime, queries->view({heads, padded_tokens, dim}),
                                         relative_keys->permute({0, 2, 1}), {heads, padded_tokens, position_count})
                                   ->view({heads, blocks, chunk, position_count});
        // HF _rel_shift pads each row by one extra column, flattens, then
        // drops the last chunk entries before restoring the context dimension.
        auto shifted = pad_axis(runtime, relative_scores, 3, 0, context + 1 - position_count)
                           ->view({heads, blocks, chunk * (context + 1)})
                           ->narrow({{2, 0, chunk * context}})
                           ->contiguous(runtime)
                           ->view(content_scores->shape());
        auto scores = same_shape<infini::ops::Add>(runtime, content_scores, shifted);
        scores = scale(runtime, scores, 1.0 / softcap_);
        scores = same_shape<infini::ops::Tanh>(runtime, scores);
        scores = scale(runtime, scores, softcap_);
        scores = same_shape<infini::ops::MaskedFill>(runtime, scores, mask, config_.attention_invalid_logits_value);
        auto probabilities = same_shape<infini::ops::Softmax>(runtime, scores, int64_t{-1},
                                                              std::optional<DataType>{fp32});
        auto attended = gemm_fp32(runtime, probabilities->view({heads * blocks, chunk, context}),
                                  values, {heads * blocks, chunk, dim});
        auto output = attended->view({heads, blocks, chunk, dim})->permute({1, 2, 0, 3})->contiguous(runtime)->view({padded_tokens, config_.hidden_size})->narrow({{0, 0, tokens}});
        return post_->forward(runtime, cast(runtime, output, input->dtype()));
    }

private:
    AudioConfig config_;
    float softcap_;
    std::shared_ptr<ClippableLinear> q_proj_, k_proj_, v_proj_, post_;
    std::shared_ptr<ReplicatedLinear> relative_k_proj_;
    Tensor per_dim_scale_, per_dim_softplus_;
};

class LightConv : public weights::ModelWeights {
public:
    LightConv(Runtime &runtime, const AudioConfig &config, DataType dtype)
        : hidden_(config.hidden_size), kernel_(config.conv_kernel_size), clipping_(clipping_limit(config, dtype)) {
        const auto norm = [&](const char *name) {
            return bind_child(name, std::make_shared<RMSNorm>(runtime, hidden_, config.rms_norm_eps, dtype));
        };
        pre_ = norm("pre_layer_norm");
        conv_norm_ = norm("conv_norm");
        start_ = bind_child("linear_start", std::make_shared<ClippableLinear>(
                                                runtime, hidden_, 2 * hidden_, dtype, config.use_clipped_linears));
        end_ = bind_child("linear_end", std::make_shared<ClippableLinear>(
                                            runtime, hidden_, hidden_, dtype, config.use_clipped_linears));
        conv_ = bind_weight("depthwise_conv1d.weight", weights::Weight(runtime, {hidden_, 1, kernel_}, dtype));
    }

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        const auto tokens = input->size(0);
        auto gates = start_->forward(runtime, pre_->forward(runtime, input));
        auto first = gates->narrow({{1, 0, hidden_}});
        auto second = gates->narrow({{1, hidden_, hidden_}})->contiguous(runtime);
        // PyTorch's fused GLU rounds the product only after the FP32 sigmoid.
        auto sig = same_shape<infini::ops::Sigmoid>(runtime, cast(runtime, second, fp32));
        auto activated = same_shape<infini::ops::Mul>(runtime, cast(runtime, first, fp32), sig);
        auto nch = cast(runtime, activated, input->dtype())->permute({1, 0})->unsqueeze(0);
        auto padded = pad_axis(runtime, nch, 2, kernel_ - 1, 0);
        auto convolved = Tensor::empty(runtime, {1, hidden_, tokens}, input->dtype());
        run<infini::ops::Conv1d>(runtime, padded, conv_, no_tensor, std::vector<int64_t>{1},
                                 std::vector<int64_t>{0}, std::vector<int64_t>{1},
                                 static_cast<int64_t>(hidden_), convolved);
        auto hidden = convolved->squeeze(0)->permute({1, 0})->contiguous(runtime);
        hidden = conv_norm_->forward(runtime, clamp(runtime, hidden, clipping_));
        hidden = end_->forward(runtime, same_shape<infini::ops::Silu>(runtime, hidden));
        return same_shape<infini::ops::Add>(runtime, hidden, input);
    }

private:
    size_t hidden_, kernel_;
    double clipping_;
    std::shared_ptr<RMSNorm> pre_, conv_norm_;
    std::shared_ptr<ClippableLinear> start_, end_;
    Tensor conv_;
};

} // namespace

class Gemma4AudioModel::SubsampleProjection : public weights::ModelWeights {
public:
    SubsampleProjection(Runtime &runtime, const AudioConfig &config, DataType dtype)
        : reduced_mel_bins_(config.subsampling_conv_channels[0] / 4) {
        const auto input_channels = config.subsampling_conv_channels[0];
        const auto output_channels = config.subsampling_conv_channels[1];
        const auto eps = static_cast<float>(config.rms_norm_eps);
        layer0_ = bind_child("layer0", std::make_shared<SubsampleLayer>(runtime, 1, input_channels, eps, dtype));
        layer1_ = bind_child("layer1", std::make_shared<SubsampleLayer>(
                                           runtime, input_channels, output_channels, eps, dtype));
        projection_ = bind_child("input_proj_linear", std::make_shared<ReplicatedLinear>(
                                                          runtime, reduced_mel_bins_ * output_channels, config.hidden_size, false, dtype));
    }

    bool accepts_mel_bins(size_t bins) const {
        return downsample(downsample(bins)) == reduced_mel_bins_;
    }

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        auto hidden = layer0_->forward(runtime, input->unsqueeze(0)->unsqueeze(0));
        hidden = layer1_->forward(runtime, hidden->permute({0, 3, 1, 2}));
        auto flattened = hidden->view({hidden->size(1), hidden->size(2) * hidden->size(3)});
        return projection_->forward(runtime, flattened);
    }

private:
    size_t reduced_mel_bins_;
    std::shared_ptr<SubsampleLayer> layer0_, layer1_;
    std::shared_ptr<ReplicatedLinear> projection_;
};

class Gemma4AudioModel::EncoderLayer : public weights::ModelWeights {
public:
    EncoderLayer(Runtime &runtime, const AudioConfig &config, DataType dtype)
        : clipping_(clipping_limit(config, dtype)) {
        ff1_ = bind_child("feed_forward1", std::make_shared<AudioFeedForward>(runtime, config, dtype));
        ff2_ = bind_child("feed_forward2", std::make_shared<AudioFeedForward>(runtime, config, dtype));
        attention_ = bind_child("self_attn", std::make_shared<AudioAttention>(runtime, config, dtype));
        conv_ = bind_child("lconv1d", std::make_shared<LightConv>(runtime, config, dtype));
        const auto norm = [&](const char *name) {
            return bind_child(name, std::make_shared<RMSNorm>(runtime, config.hidden_size, 1e-6, dtype));
        };
        pre_attention_ = norm("norm_pre_attn");
        post_attention_ = norm("norm_post_attn");
        out_ = norm("norm_out");
    }

    Tensor forward(Runtime &runtime, const Tensor &input, const Tensor &positions, const Tensor &mask) const {
        auto residual = ff1_->forward(runtime, input);
        auto hidden = pre_attention_->forward(runtime, clamp(runtime, residual, clipping_));
        hidden = attention_->forward(runtime, hidden, positions, mask);
        hidden = post_attention_->forward(runtime, clamp(runtime, hidden, clipping_));
        hidden = same_shape<infini::ops::Add>(runtime, hidden, residual);
        hidden = ff2_->forward(runtime, conv_->forward(runtime, hidden));
        return out_->forward(runtime, clamp(runtime, hidden, clipping_));
    }

private:
    double clipping_;
    std::shared_ptr<AudioFeedForward> ff1_, ff2_;
    std::shared_ptr<AudioAttention> attention_;
    std::shared_ptr<LightConv> conv_;
    std::shared_ptr<RMSNorm> pre_attention_, post_attention_, out_;
};

class Gemma4AudioModel::OutputProjection : public weights::ModelWeights {
public:
    OutputProjection(Runtime &runtime, const AudioConfig &config, DataType dtype)
        : weight_(bind_weight("weight", weights::Weight(runtime, {config.output_proj_dims, config.hidden_size}, dtype))),
          bias_(bind_weight("bias", weights::Weight(runtime, {config.output_proj_dims}, dtype))) {}

    void process_weights_after_loading(Runtime &runtime, bool) override {
        weight_fp32_ = cast(runtime, weight_, fp32);
        bias_fp32_ = cast(runtime, bias_, fp32);
    }

    Tensor forward(Runtime &runtime, const Tensor &input) const {
        // Add bias to the FP32 accumulator before rounding, as in HF Linear.
        auto hidden = gemm_fp32(runtime, cast(runtime, input, fp32), weight_fp32_->permute({1, 0}),
                                {input->size(0), bias_->size(0)});
        return cast(runtime, same_shape<infini::ops::Add>(runtime, hidden, bias_fp32_), input->dtype());
    }

private:
    Tensor weight_, bias_, weight_fp32_, bias_fp32_;
};

Gemma4AudioModel::Gemma4AudioModel(Runtime &runtime, const AudioConfig &config, DataType dtype)
    : config_(config), dtype_(dtype), positions_(relative_positions(runtime, config, dtype)) {
    subsample_ = bind_child("subsample_conv_projection", std::make_shared<SubsampleProjection>(runtime, config, dtype));
    for (size_t i = 0; i < config.num_hidden_layers; ++i) {
        layers_.push_back(bind_child("layers." + std::to_string(i), std::make_shared<EncoderLayer>(runtime, config, dtype)));
    }
    output_proj_ = bind_child("output_proj", std::make_shared<OutputProjection>(runtime, config, dtype));
}

Tensor Gemma4AudioModel::forward(Runtime &runtime, const Tensor &features, size_t soft_tokens) const {
    const auto device = runtime.device().type();
    if ((device != Device::Type::kMetax && device != Device::Type::kNvidia)
        || !features || features->device() != runtime.device() || features->ndim() != 2
        || !subsample_->accepts_mel_bins(features->size(1))
        || (features->dtype() != fp32 && features->dtype() != dtype_)) {
        throw std::invalid_argument("Gemma 4 audio requires unpadded [frames, mel bins] features on a MetaX or CUDA device");
    }
    if (!soft_tokens || downsample(downsample(features->size(0))) != soft_tokens) {
        throw std::invalid_argument("Gemma 4 audio token span does not match its downsampled frame count");
    }
    auto hidden = subsample_->forward(runtime, cast(runtime, features, dtype_)->contiguous(runtime));
    const auto mask = invalid_attention_positions(runtime, soft_tokens, config_);
    for (const auto &layer : layers_) {
        hidden = layer->forward(runtime, hidden, positions_, mask);
    }
    return output_proj_->forward(runtime, hidden);
}

} // namespace infinilm::models::gemma4
