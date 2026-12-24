#include "gemma4_audio.hpp"
#include "../../layers/linear/dense.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4 {

namespace {

std::vector<bool> mask_tensor_to_host(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &mask) {
    if (mask->ndim() != 1) {
        throw std::invalid_argument("Gemma4 audio mask must be 1D");
    }
    const size_t n = mask->numel();
    auto bytes = download_contiguous(runtime, mask);
    std::vector<bool> result(n, false);
    const size_t elem = bytes.size() / std::max<size_t>(1, n);
    for (size_t i = 0; i < n; ++i) {
        if (mask->dtype() == infinilm::runtime::DataType::kBFloat16 && elem >= 2) {
            uint16_t bits = 0;
            std::memcpy(&bits, bytes.data() + i * elem, sizeof(bits));
            result[i] = bits != 0;
        } else if (mask->dtype() == infinilm::runtime::DataType::kFloat32 && elem >= 4) {
            float value = 0.0f;
            std::memcpy(&value, bytes.data() + i * elem, sizeof(value));
            result[i] = value != 0.0f;
        } else if (elem >= 1) {
            result[i] = bytes[i * elem] != 0;
        }
    }
    return result;
}

} // namespace

Gemma4AudioSubSample::Gemma4AudioSubSample(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : hidden_size_(spec.hidden_size),
      conv_channels_0_(spec.subsampling_conv_channels_0),
      conv_channels_1_(spec.subsampling_conv_channels_1),
      rms_norm_eps_(spec.rms_norm_eps) {
    runtime.assertOwnerThread();
    try {
        const size_t proj_input_dim = (conv_channels_0_ / 4) * conv_channels_1_;
        input_proj_linear_ = this->bind_child(
            "input_proj_linear",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, proj_input_dim, hidden_size_, false, dtype));
        layer0_conv_weight_ = this->bind_weight(
            "layer0.conv.weight",
            infinilm::weights::Weight(
                runtime, {conv_channels_0_, 1, 3, 3}, dtype));
        layer0_norm_weight_ = this->bind_weight(
            "layer0.norm.weight",
            infinilm::weights::Weight(runtime, {conv_channels_0_}, dtype));
        layer1_conv_weight_ = this->bind_weight(
            "layer1.conv.weight",
            infinilm::weights::Weight(
                runtime, {conv_channels_1_, conv_channels_0_, 3, 3}, dtype));
        layer1_norm_weight_ = this->bind_weight(
            "layer1.norm.weight",
            infinilm::weights::Weight(runtime, {conv_channels_1_}, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

std::pair<infinilm::runtime::Tensor, std::vector<bool>> Gemma4AudioSubSample::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features,
    const std::vector<bool> &input_mask) const {
    const size_t time = input_features->size(0);
    if (input_features->size(1) != 128) {
        throw std::invalid_argument("Gemma4 audio input_features must have 128 mel bins");
    }
    if (input_mask.size() != time) {
        throw std::invalid_argument("Gemma4 audio mask length mismatch");
    }
    auto x = input_features->view({1, 1, time, 128});
    bool all_input_valid = true;
    for (size_t i = 0; i < time; ++i) {
        if (!input_mask[i]) {
            all_input_valid = false;
            break;
        }
    }
    if (!all_input_valid) {
        std::vector<float> mask_values(time);
        for (size_t i = 0; i < time; ++i) {
            mask_values[i] = input_mask[i] ? 1.0f : 0.0f;
        }
        auto mask_tensor = upload_bf16(runtime, mask_values, {1, 1, time, 1});
        x = gemma4_mul_tensor(runtime, x, mask_tensor);
    }

    // Layer0: Conv2d(k=3,s=2,p=1) -> LayerNorm(C) -> ReLU.
    auto conv0 = gemma4_conv2d(runtime, x, layer0_conv_weight_);
    const size_t t0 = conv0->size(2);
    const size_t w0 = conv0->size(3);
    auto norm0_in = conv0->permute({0, 2, 3, 1})->contiguous(runtime)->view({t0 * w0, conv_channels_0_});
    auto norm0 = gemma4_layer_norm(
        runtime, norm0_in, layer0_norm_weight_, static_cast<float>(rms_norm_eps_));
    auto act0 = gemma4_relu(runtime, norm0);
    auto h0 = act0->view({1, t0, w0, conv_channels_0_})
                  ->permute({0, 3, 1, 2})
                  ->contiguous(runtime);

    std::vector<bool> mask0(t0, false);
    bool all_mask0_valid = true;
    for (size_t i = 0; i < t0; ++i) {
        const size_t src = i * 2;
        mask0[i] = src < time ? input_mask[src] : false;
        if (!mask0[i]) {
            all_mask0_valid = false;
        }
    }
    if (!all_mask0_valid) {
        std::vector<float> mask0_values(t0, 0.0f);
        for (size_t i = 0; i < t0; ++i) {
            mask0_values[i] = mask0[i] ? 1.0f : 0.0f;
        }
        auto mask0_tensor = upload_bf16(runtime, mask0_values, {1, 1, t0, 1});
        h0 = gemma4_mul_tensor(runtime, h0, mask0_tensor);
    }

    // Layer1.
    auto conv1 = gemma4_conv2d(runtime, h0, layer1_conv_weight_);
    const size_t t1 = conv1->size(2);
    const size_t w1 = conv1->size(3);
    auto norm1_in = conv1->permute({0, 2, 3, 1})->contiguous(runtime)->view({t1 * w1, conv_channels_1_});
    auto norm1 = gemma4_layer_norm(
        runtime, norm1_in, layer1_norm_weight_, static_cast<float>(rms_norm_eps_));
    auto act1 = gemma4_relu(runtime, norm1);

    std::vector<bool> mask1(t1, false);
    for (size_t i = 0; i < t1; ++i) {
        const size_t src = i * 2;
        mask1[i] = src < t0 ? mask0[src] : false;
    }

    // act1 is already laid out as [t1, w1, conv_channels_1_], matching
    // HF hidden_states.permute(0, 2, 3, 1).contiguous().reshape(1, t1, -1).
    auto merged = act1->view({t1, w1 * conv_channels_1_});
    auto projected = input_proj_linear_->forward(runtime, merged);
    return {projected, mask1};
}

Gemma4AudioFeedForward::Gemma4AudioFeedForward(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : residual_weight_(spec.residual_weight),
      gradient_clipping_(spec.gradient_clipping) {
    runtime.assertOwnerThread();
    try {
        ffw_layer_1_ = this->bind_child(
            "ffw_layer_1",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size * 4, dtype,
                spec.use_clipped_linears));
        ffw_layer_2_ = this->bind_child(
            "ffw_layer_2",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size * 4, spec.hidden_size, dtype,
                spec.use_clipped_linears));
        pre_layer_norm_ = this->bind_child(
            "pre_layer_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        post_layer_norm_ = this->bind_child(
            "post_layer_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4AudioFeedForward::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto residual = hidden_states;
    const double clip = std::min(
        gradient_clipping_,
        static_cast<double>(std::numeric_limits<float>::max()));
    const bool apply_grad_clip = clip < 1e9;
    auto x = apply_grad_clip ? gemma4_clamp_scalar(runtime, residual, -clip, clip) : residual;
    x = pre_layer_norm_->forward(runtime, x);
    x = ffw_layer_1_->forward(runtime, x);
    x = gemma4_silu(runtime, x);
    x = ffw_layer_2_->forward(runtime, x);
    if (apply_grad_clip) {
        x = gemma4_clamp_scalar(runtime, x, -clip, clip);
    }
    x = post_layer_norm_->forward(runtime, x);
    auto out = infinilm::runtime::Tensor::empty(runtime, residual->shape(), residual->dtype());
    gemma4_op_checked("AudioAddScaled", [&] {
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
            residual, x, residual_weight_, out);
    });
    return out;
}

Gemma4AudioAttention::Gemma4AudioAttention(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : num_heads_(spec.num_heads),
      head_dim_(spec.head_dim),
      hidden_size_(spec.hidden_size),
      attention_logit_cap_(spec.attention_logit_cap),
      k_scale_(std::log(1.0 + std::exp(1.0)) / std::log(2.0)) {
    runtime.assertOwnerThread();
    try {
        q_proj_ = this->bind_child(
            "q_proj",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size, dtype,
                spec.use_clipped_linears));
        k_proj_ = this->bind_child(
            "k_proj",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size, dtype,
                spec.use_clipped_linears));
        v_proj_ = this->bind_child(
            "v_proj",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size, dtype,
                spec.use_clipped_linears));
        post_ = this->bind_child(
            "post",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size, dtype,
                spec.use_clipped_linears));
        relative_k_proj_ = this->bind_child(
            "relative_k_proj",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, spec.hidden_size, spec.hidden_size, false, dtype));
        per_dim_scale_ = this->bind_weight(
            "per_dim_scale",
            infinilm::weights::Weight(runtime, {spec.head_dim}, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

void Gemma4AudioAttention::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    if (!q_dim_scale_ready_) {
        // per_dim_scale is a learned constant; compute softplus + q_scale once at
        // load instead of re-running two kernels for every audio layer request.
        const double q_scale = std::pow(static_cast<double>(head_dim_), -0.5) / std::log(2.0);
        auto tmp = gemma4_softplus(runtime, per_dim_scale_);
        tmp = gemma4_mul_scalar(runtime, tmp, q_scale);
        q_dim_scale_ = gemma4_persist_tensor(runtime, tmp);
        q_dim_scale_ready_ = true;
    }
    if (!qkv_weight_ && !pre_transpose
        && q_proj_->has_same_input_bounds(*k_proj_)
        && q_proj_->has_same_input_bounds(*v_proj_)) {
        auto qw = q_proj_->weight();
        auto kw = k_proj_->weight();
        auto vw = v_proj_->weight();
        if (qw && kw && vw && qw->ndim() == 2 && kw->ndim() == 2 && vw->ndim() == 2
            && qw->size(1) == kw->size(1) && qw->size(1) == vw->size(1)
            && qw->dtype() == kw->dtype() && qw->dtype() == vw->dtype()) {
            const size_t qd = qw->size(0), kd = kw->size(0), vd = vw->size(0), in_d = qw->size(1);
            auto merged = infinilm::runtime::Tensor::empty_parameter(
                runtime, {qd + kd + vd, in_d}, qw->dtype());
            merged->narrow({{0, 0, qd}})->copy_from(runtime, qw);
            merged->narrow({{0, qd, kd}})->copy_from(runtime, kw);
            merged->narrow({{0, qd + kd, vd}})->copy_from(runtime, vw);
            if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
                runtime.syncStream();
            }
            qkv_weight_ = std::move(merged);
            q_proj_->release_linear();
            k_proj_->release_linear();
            v_proj_->release_linear();
        }
    }
}

infinilm::runtime::Tensor Gemma4AudioAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &pos_embed,
    const infinilm::runtime::Tensor &rel_index,
    const infinilm::runtime::Tensor &attn_mask,
    const infinilm::runtime::Tensor &zero_col) const {
    const size_t time = hidden_states->size(0);
    infinilm::runtime::Tensor q_h, k_h, v_h;
    if (qkv_weight_) {
        auto clamped = q_proj_->clamp_input(runtime, hidden_states);
        auto qkv = infinilm::layers::linear::dense_projection(
            runtime, clamped, qkv_weight_,
            std::optional<infinilm::runtime::Tensor>{}, 1.0f,
            std::optional<infinilm::runtime::DataType>{}, false,
            infinilm::runtime::Tensor{});
        const size_t d = num_heads_ * head_dim_;
        const auto row_stride = qkv->stride(0);
        const auto hd_stride = static_cast<ptrdiff_t>(head_dim_);
        auto q_s = qkv->narrow({{1, 0, d}});
        auto k_s = qkv->narrow({{1, d, d}});
        auto v_s = qkv->narrow({{1, 2 * d, d}});
        if (q_proj_->has_output_bounds()) {
            q_h = q_proj_->clamp_output(runtime, q_s)
                      ->view({time, num_heads_, head_dim_})
                      ->permute({1, 0, 2})
                      ->contiguous(runtime);
        } else {
            q_h = q_s->as_strided({num_heads_, time, head_dim_}, {hd_stride, row_stride, 1})
                      ->contiguous(runtime);
        }
        if (k_proj_->has_output_bounds()) {
            k_h = k_proj_->clamp_output(runtime, k_s)
                      ->view({time, num_heads_, head_dim_})
                      ->permute({1, 0, 2})
                      ->contiguous(runtime);
        } else {
            k_h = k_s->as_strided({num_heads_, time, head_dim_}, {hd_stride, row_stride, 1})
                      ->contiguous(runtime);
        }
        if (v_proj_->has_output_bounds()) {
            v_h = v_proj_->clamp_output(runtime, v_s)
                      ->view({time, num_heads_, head_dim_})
                      ->permute({1, 0, 2})
                      ->contiguous(runtime);
        } else {
            v_h = v_s->as_strided({num_heads_, time, head_dim_}, {hd_stride, row_stride, 1})
                      ->contiguous(runtime);
        }
    } else if (q_proj_->has_same_input_bounds(*k_proj_) && q_proj_->has_same_input_bounds(*v_proj_)) {
        auto clamped = q_proj_->clamp_input(runtime, hidden_states);
        q_h = q_proj_->forward_preclamped(runtime, clamped)->view({time, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime);
        k_h = k_proj_->forward_preclamped(runtime, clamped)->view({time, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime);
        v_h = v_proj_->forward_preclamped(runtime, clamped)->view({time, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime);
    } else {
        q_h = q_proj_->forward(runtime, hidden_states)->view({time, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime);
        k_h = k_proj_->forward(runtime, hidden_states)->view({time, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime);
        v_h = v_proj_->forward(runtime, hidden_states)->view({time, num_heads_, head_dim_})->permute({1, 0, 2})->contiguous(runtime);
    }

    q_h = gemma4_mul_tensor(runtime, q_h, q_dim_scale_->view({1, 1, head_dim_}));
    auto k_t = k_h->permute({0, 2, 1});
    const float inv_cap = static_cast<float>(1.0 / attention_logit_cap_);
    auto scores = gemma4_gemm(runtime, q_h, k_t, static_cast<float>(k_scale_) * inv_cap);

    if (!rel_keys_ready_) {
        auto pos_input = pos_embed;
        auto rel_keys = relative_k_proj_->forward(runtime, pos_input)
                            ->view({pos_embed->size(0), num_heads_, head_dim_});
        rel_keys_cache_ = gemma4_persist_tensor(
            runtime, rel_keys->permute({1, 2, 0})->contiguous(runtime));
        rel_keys_ready_ = true;
    }
    auto rel_scores = gemma4_gemm(runtime, q_h, rel_keys_cache_, inv_cap)->view({num_heads_, time, pos_embed->size(0)});
    auto rel_padded = gemma4_cat(runtime, {rel_scores, zero_col}, 2);
    // Single batched 3D gather across all heads (replaces per-head narrow+copy+gather loop).
    auto bias = gemma4_gather(runtime, rel_padded, rel_index, 2);
    scores = gemma4_add(runtime, scores, bias);
    scores = gemma4_tanh(runtime, scores);
    scores = gemma4_mul_scalar(runtime, scores, attention_logit_cap_);
    scores = gemma4_add(runtime, scores, attn_mask);
    scores = gemma4_softmax(runtime, scores, -1);
    auto out_h = gemma4_gemm(runtime, scores, v_h, 1.0f);
    auto merged = out_h->permute({1, 0, 2})->contiguous(runtime)->view({time, hidden_size_});
    return post_->forward(runtime, merged);
}

Gemma4AudioLightConv::Gemma4AudioLightConv(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : hidden_size_(spec.hidden_size),
      gradient_clipping_(spec.gradient_clipping) {
    runtime.assertOwnerThread();
    try {
        linear_start_ = this->bind_child(
            "linear_start",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size * 2, dtype,
                spec.use_clipped_linears));
        linear_end_ = this->bind_child(
            "linear_end",
            std::make_shared<Gemma4ClippableLinear>(
                runtime, spec.hidden_size, spec.hidden_size, dtype,
                spec.use_clipped_linears));
        pre_layer_norm_ = this->bind_child(
            "pre_layer_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        conv_norm_ = this->bind_child(
            "conv_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        depthwise_conv_weight_ = this->bind_weight(
            "depthwise_conv1d.weight",
            infinilm::weights::Weight(
                runtime, {spec.hidden_size, 1, spec.conv_kernel_size}, dtype));
        causal_pad_zeros_ = gemma4_make_zeros(
            runtime, {1, spec.hidden_size, spec.conv_kernel_size - 1}, dtype, true);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4AudioLightConv::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    const size_t time = hidden_states->size(0);
    auto residual = hidden_states;
    auto x = pre_layer_norm_->forward(runtime, hidden_states);
    x = linear_start_->forward(runtime, x);
    x = gemma4_glu(runtime, x);
    auto x3 = x->view({1, time, hidden_size_})
                  ->permute({0, 2, 1})
                  ->contiguous(runtime);
    auto padded = gemma4_cat(runtime, {causal_pad_zeros_, x3}, 2);
    auto conv = gemma4_conv1d(
        runtime, padded, depthwise_conv_weight_,
        static_cast<int64_t>(hidden_size_));
    auto conv2 = conv->permute({0, 2, 1})->contiguous(runtime)->view({time, hidden_size_});
    const double clip = std::min(
        gradient_clipping_,
        static_cast<double>(std::numeric_limits<float>::max()));
    if (clip < 1e9) {
        conv2 = gemma4_clamp_scalar(runtime, conv2, -clip, clip);
    }
    conv2 = conv_norm_->forward(runtime, conv2);
    conv2 = gemma4_silu(runtime, conv2);
    conv2 = linear_end_->forward(runtime, conv2);
    return gemma4_add(runtime, residual, conv2);
}

Gemma4AudioLayer::Gemma4AudioLayer(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : gradient_clipping_(spec.gradient_clipping) {
    runtime.assertOwnerThread();
    try {
        feed_forward1_ = this->bind_child(
            "feed_forward1",
            std::make_shared<Gemma4AudioFeedForward>(runtime, spec, dtype));
        feed_forward2_ = this->bind_child(
            "feed_forward2",
            std::make_shared<Gemma4AudioFeedForward>(runtime, spec, dtype));
        self_attn_ = this->bind_child(
            "self_attn",
            std::make_shared<Gemma4AudioAttention>(runtime, spec, dtype));
        lconv1d_ = this->bind_child(
            "lconv1d",
            std::make_shared<Gemma4AudioLightConv>(runtime, spec, dtype));
        norm_pre_attn_ = this->bind_child(
            "norm_pre_attn",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        norm_post_attn_ = this->bind_child(
            "norm_post_attn",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        norm_out_ = this->bind_child(
            "norm_out",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4AudioLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &pos_embed,
    const infinilm::runtime::Tensor &rel_index,
    const infinilm::runtime::Tensor &attn_mask,
    const infinilm::runtime::Tensor &zero_col) const {
    const double clip = std::min(
        gradient_clipping_,
        static_cast<double>(std::numeric_limits<float>::max()));
    const bool apply_grad_clip = clip < 1e9;
    auto x = feed_forward1_->forward(runtime, hidden_states);
    auto residual = x;
    if (apply_grad_clip) {
        x = gemma4_clamp_scalar(runtime, x, -clip, clip);
    }
    x = norm_pre_attn_->forward(runtime, x);
    x = self_attn_->forward(runtime, x, pos_embed, rel_index, attn_mask, zero_col);
    if (apply_grad_clip) {
        x = gemma4_clamp_scalar(runtime, x, -clip, clip);
    }
    x = norm_post_attn_->forward(runtime, x);
    x = gemma4_add(runtime, x, residual);
    x = lconv1d_->forward(runtime, x);
    x = feed_forward2_->forward(runtime, x);
    if (apply_grad_clip) {
        x = gemma4_clamp_scalar(runtime, x, -clip, clip);
    }
    return norm_out_->forward(runtime, x);
}

Gemma4AudioTower::Gemma4AudioTower(
    infinilm::runtime::Runtime &runtime,
    const Gemma4AudioSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : spec_(spec) {
    runtime.assertOwnerThread();
    try {
        subsample_ = this->bind_child(
            "subsample_conv_projection",
            std::make_shared<Gemma4AudioSubSample>(runtime, spec, dtype));
        layers_.reserve(spec.num_layers);
        for (size_t i = 0; i < spec.num_layers; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4AudioLayer>(runtime, spec, dtype)));
        }
        output_proj_ = this->bind_child(
            "output_proj",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, spec.hidden_size, spec.output_proj_dims, true, dtype));
        const size_t context_size = spec.attention_chunk_size
                                  + (spec.attention_context_left > 0 ? spec.attention_context_left - 1 : 0)
                                  + spec.attention_context_right;
        const size_t num_pos = context_size / 2 + 1;
        const size_t num_timescales = spec.hidden_size / 2;
        std::vector<float> pos_vals(num_pos * spec.hidden_size, 0.0f);
        std::vector<double> inv(num_timescales);
        const double log_inc = std::log(10000.0)
                             / std::max<double>(1.0, static_cast<double>(num_timescales - 1));
        for (size_t j = 0; j < num_timescales; ++j) {
            inv[j] = std::exp(-static_cast<double>(j) * log_inc);
        }
        for (size_t r = 0; r < num_pos; ++r) {
            const double pos = static_cast<double>(context_size / 2) - static_cast<double>(r);
            for (size_t j = 0; j < num_timescales; ++j) {
                const double angle = pos * inv[j];
                pos_vals[r * spec.hidden_size + j] = static_cast<float>(std::sin(angle));
                pos_vals[r * spec.hidden_size + num_timescales + j] = static_cast<float>(std::cos(angle));
            }
        }
        pos_embed_ = upload_bf16(runtime, pos_vals, {num_pos, spec.hidden_size}, true);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4AudioTower::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input_features,
    const infinilm::runtime::Tensor &input_mask) const {
    if (!spec_.present) {
        throw std::runtime_error("Gemma4 audio tower is not configured");
    }
    auto mask_host = mask_tensor_to_host(runtime, input_mask);
    auto [hidden, mask_out] = subsample_->forward(runtime, input_features, mask_host);
    const size_t time = hidden->size(0);
    const auto hidden_dtype = hidden->dtype();
    if (!cached_rel_index_ || !cached_attn_mask_ || !cached_zero_col_
        || cached_dtype_ != hidden_dtype || cached_mask_ != mask_out) {
        const size_t num_pos = pos_embed_->size(0);
        const int64_t left_window = spec_.attention_context_left > 0
                                      ? static_cast<int64_t>(spec_.attention_context_left - 1)
                                      : 0;
        const int64_t right_window = static_cast<int64_t>(spec_.attention_context_right);

        std::vector<int64_t> rel_idx(time * time, static_cast<int64_t>(num_pos));
        std::vector<float> mask_vals(time * time, -1e9f);
        for (size_t p = 0; p < time; ++p) {
            if (!mask_out[p]) {
                continue;
            }
            const size_t k_lo = p >= static_cast<size_t>(left_window > 0 ? left_window - 1 : 0)
                                  ? p - static_cast<size_t>(left_window > 0 ? left_window - 1 : 0)
                                  : 0;
            const size_t k_hi = std::min<size_t>(
                time, p + static_cast<size_t>(right_window > 0 ? right_window : 1));
            for (size_t k = k_lo; k < k_hi; ++k) {
                const int64_t dist = static_cast<int64_t>(p) - static_cast<int64_t>(k);
                const bool in_window = (dist >= 0 && dist < left_window)
                                    || (dist < 0 && -dist < right_window);
                if (mask_out[k] && in_window) {
                    rel_idx[p * time + k] = left_window - dist;
                    mask_vals[p * time + k] = 0.0f;
                }
            }
        }
        std::vector<int64_t> rel_idx_3d(spec_.num_heads * time * time);
        for (size_t h = 0; h < spec_.num_heads; ++h) {
            std::memcpy(rel_idx_3d.data() + h * time * time, rel_idx.data(), time * time * sizeof(int64_t));
        }
        cached_rel_index_ = upload_i64(runtime, rel_idx_3d, {spec_.num_heads, time, time}, true);
        cached_attn_mask_ = upload_bf16(runtime, mask_vals, {time, time}, true);
        cached_zero_col_ = gemma4_make_zeros(runtime, {spec_.num_heads, time, 1}, hidden_dtype, true);
        cached_mask_ = mask_out;
        cached_dtype_ = hidden_dtype;
    }

    for (const auto &layer : layers_) {
        hidden = layer->forward(
            runtime, hidden, pos_embed_, cached_rel_index_, cached_attn_mask_, cached_zero_col_);
    }
    auto output = output_proj_->forward(runtime, hidden);
    std::vector<int64_t> valid_rows;
    for (size_t i = 0; i < mask_out.size(); ++i) {
        if (mask_out[i]) {
            valid_rows.push_back(static_cast<int64_t>(i));
        }
    }
    if (valid_rows.size() == mask_out.size()) {
        return output;
    }
    auto row_idx = upload_i64(runtime, valid_rows, {valid_rows.size()});
    return gemma4_embedding(runtime, row_idx, output)
        ->view({valid_rows.size(), spec_.output_proj_dims});
}

} // namespace infinilm::models::gemma4
