#include "gemma4_vision.hpp"
#include "../../layers/linear/dense.hpp"

#include "../../models/models_registry.hpp"

#include <algorithm>
#include <base/flash_attn_varlen_func.h>
#include <base/rotary_embedding.h>
#include <base/sum.h>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

Gemma4ClippableLinear::Gemma4ClippableLinear(
    infinilm::runtime::Runtime &runtime,
    size_t in_features,
    size_t out_features,
    const infinilm::runtime::DataType &dtype,
    bool use_clipped_linears)
    : use_clipped_linears_(use_clipped_linears) {
    runtime.assertOwnerThread();
    try {
        linear_ = this->bind_child(
            "linear",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, in_features, out_features, false, dtype));
        if (use_clipped_linears_) {
            input_min_w_ = this->bind_weight("input_min", infinilm::weights::Weight(runtime, {1}, dtype));
            input_max_w_ = this->bind_weight("input_max", infinilm::weights::Weight(runtime, {1}, dtype));
            output_min_w_ = this->bind_weight("output_min", infinilm::weights::Weight(runtime, {1}, dtype));
            output_max_w_ = this->bind_weight("output_max", infinilm::weights::Weight(runtime, {1}, dtype));
        }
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

void Gemma4ClippableLinear::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    if (!use_clipped_linears_ || bounds_ready_) {
        return;
    }
    const infinilm::runtime::Device cpu_device{
        infinilm::runtime::Device::Type::kCpu, 0};
    auto to_cpu = [&](const infinilm::runtime::Tensor &t) {
        return t->device().type() == infinilm::runtime::Device::Type::kCpu
                 ? t
                 : t->to(runtime, cpu_device);
    };
    auto h_in_min = to_cpu(input_min_w_);
    auto h_in_max = to_cpu(input_max_w_);
    auto h_out_min = to_cpu(output_min_w_);
    auto h_out_max = to_cpu(output_max_w_);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    input_min_ = tensor_scalar_to_double(h_in_min);
    input_max_ = tensor_scalar_to_double(h_in_max);
    output_min_ = tensor_scalar_to_double(h_out_min);
    output_max_ = tensor_scalar_to_double(h_out_max);
    bounds_ready_ = true;
}

bool Gemma4ClippableLinear::has_same_input_bounds(const Gemma4ClippableLinear &other) const {
    if (use_clipped_linears_ != other.use_clipped_linears_) {
        return false;
    }
    if (!use_clipped_linears_) {
        return true;
    }
    return bounds_ready_ && other.bounds_ready_
        && input_min_ == other.input_min_ && input_max_ == other.input_max_;
}

infinilm::runtime::Tensor Gemma4ClippableLinear::clamp_input(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) const {
    auto x = input;
    if (use_clipped_linears_) {
        if (!bounds_ready_) {
            throw std::runtime_error("Gemma4 clippable linear bounds were not initialized");
        }
        if (std::isfinite(input_min_) || std::isfinite(input_max_)) {
            const double lo = std::isfinite(input_min_) ? input_min_ : -std::numeric_limits<double>::max();
            const double hi = std::isfinite(input_max_) ? input_max_ : std::numeric_limits<double>::max();
            x = gemma4_clamp_scalar(runtime, x, lo, hi);
        }
    }
    return x;
}

bool Gemma4ClippableLinear::has_output_bounds() const {
    return use_clipped_linears_ && bounds_ready_
        && (std::isfinite(output_min_) || std::isfinite(output_max_));
}

infinilm::runtime::Tensor Gemma4ClippableLinear::clamp_output(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &output) const {
    if (!use_clipped_linears_) {
        return output;
    }
    if (!bounds_ready_) {
        throw std::runtime_error("Gemma4 clippable linear bounds were not initialized");
    }
    if (std::isfinite(output_min_) || std::isfinite(output_max_)) {
        const double lo = std::isfinite(output_min_) ? output_min_ : -std::numeric_limits<double>::max();
        const double hi = std::isfinite(output_max_) ? output_max_ : std::numeric_limits<double>::max();
        auto src = output->is_contiguous() ? output : output->contiguous(runtime);
        return gemma4_clamp_scalar(runtime, src, lo, hi);
    }
    return output;
}

infinilm::runtime::Tensor Gemma4ClippableLinear::forward_preclamped(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &preclamped_input) const {
    auto x = preclamped_input;
    auto out = linear_->forward(runtime, x);
    return clamp_output(runtime, out);
}

infinilm::runtime::Tensor Gemma4ClippableLinear::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) const {
    return forward_preclamped(runtime, clamp_input(runtime, input));
}

Gemma4Embedder::Gemma4Embedder(
    infinilm::runtime::Runtime &runtime,
    size_t multimodal_hidden_size,
    size_t text_hidden_size,
    double rms_norm_eps,
    const infinilm::runtime::DataType &dtype)
    : multimodal_hidden_size_(multimodal_hidden_size),
      rms_norm_eps_(rms_norm_eps) {
    runtime.assertOwnerThread();
    try {
        norm_weight_ = gemma4_make_ones(runtime, {multimodal_hidden_size}, dtype);
        embedding_projection_ = this->bind_child(
            "embedding_projection",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, multimodal_hidden_size, text_hidden_size, false, dtype));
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

infinilm::runtime::Tensor Gemma4Embedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &inputs) const {
    auto normed = gemma4_rms_norm_raw(
        runtime, inputs, norm_weight_, static_cast<float>(rms_norm_eps_));
    return embedding_projection_->forward(runtime, normed);
}

Gemma4VisionPatchEmbedder::Gemma4VisionPatchEmbedder(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : hidden_size_(spec.hidden_size),
      position_embedding_size_(spec.position_embedding_size) {
    runtime.assertOwnerThread();
    try {
        const size_t patch_dim = 3 * spec.patch_size * spec.patch_size;
        input_proj_ = this->bind_child(
            "input_proj",
            std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
                runtime, patch_dim, spec.hidden_size, false, dtype));
        position_embedding_table_ = this->bind_weight(
            "position_embedding_table",
            infinilm::weights::Weight(
                runtime, {2, spec.position_embedding_size, spec.hidden_size}, dtype));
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

infinilm::runtime::Tensor Gemma4VisionPatchEmbedder::compute_pos_emb(
    infinilm::runtime::Runtime &runtime,
    const std::vector<int64_t> &positions) const {
    const size_t patches = positions.size() / 2;
    std::vector<int64_t> xs(patches);
    std::vector<int64_t> ys(patches);
    for (size_t i = 0; i < patches; ++i) {
        xs[i] = std::max<int64_t>(0, positions[2 * i]);
        ys[i] = std::max<int64_t>(0, positions[2 * i + 1]);
    }
    auto x_dev = upload_i64(runtime, xs, {patches});
    auto y_dev = upload_i64(runtime, ys, {patches});
    auto table0_v = position_embedding_table_->narrow({{0, 0, 1}})->squeeze(0);
    auto table1_v = position_embedding_table_->narrow({{0, 1, 1}})->squeeze(0);
    auto table0 = table0_v->is_contiguous() ? table0_v : table0_v->contiguous(runtime);
    auto table1 = table1_v->is_contiguous() ? table1_v : table1_v->contiguous(runtime);
    auto x_emb = gemma4_embedding(runtime, x_dev, table0);
    auto y_emb = gemma4_embedding(runtime, y_dev, table1);
    return gemma4_add(runtime, x_emb, y_emb);
}

infinilm::runtime::Tensor Gemma4VisionPatchEmbedder::forward_with_pos_emb(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixels,
    const infinilm::runtime::Tensor &pos_emb) const {
    auto x = pixels;
    auto proj = input_proj_->forward(runtime, x);
    return gemma4_add(runtime, proj, pos_emb);
}

infinilm::runtime::Tensor Gemma4VisionPatchEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixels,
    const std::vector<int64_t> &positions) const {
    const size_t patches = pixels->size(0);
    if (positions.size() != patches * 2) {
        throw std::invalid_argument("Gemma4 vision positions shape mismatch");
    }
    auto pos_emb = compute_pos_emb(runtime, positions);
    return forward_with_pos_emb(runtime, pixels, pos_emb);
}

namespace {

// Build NeoX cos_sin caches for axial 2D RoPE:
// cs_x[p, 0..inv_count-1] = cos(x), cs_x[p, inv_count..seg_dim-1] = sin(x)
// cs_y[p, 0..inv_count-1] = cos(y), cs_y[p, inv_count..seg_dim-1] = sin(y)
void build_vision_rope_cos_sin(
    const std::vector<int64_t> &positions,
    size_t head_dim,
    double theta,
    std::vector<float> &cs_x,
    std::vector<float> &cs_y) {
    const size_t patches = positions.size() / 2;
    const size_t seg_dim = head_dim / 2;
    const size_t inv_count = head_dim / 4;
    cs_x.resize(patches * seg_dim);
    cs_y.resize(patches * seg_dim);
    std::vector<double> inv_freq(inv_count);
    for (size_t j = 0; j < inv_count; ++j) {
        const double exponent = 2.0 * static_cast<double>(j) / static_cast<double>(seg_dim);
        inv_freq[j] = 1.0 / std::pow(theta, exponent);
    }
    for (size_t p = 0; p < patches; ++p) {
        const double x = static_cast<double>(positions[2 * p]);
        const double y = static_cast<double>(positions[2 * p + 1]);
        const size_t base = p * seg_dim;
        for (size_t j = 0; j < inv_count; ++j) {
            cs_x[base + j] = static_cast<float>(std::cos(x * inv_freq[j]));
            cs_x[base + inv_count + j] = static_cast<float>(std::sin(x * inv_freq[j]));
            cs_y[base + j] = static_cast<float>(std::cos(y * inv_freq[j]));
            cs_y[base + inv_count + j] = static_cast<float>(std::sin(y * inv_freq[j]));
        }
    }
}

} // namespace

Gemma4VisionAttention::Gemma4VisionAttention(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : num_heads_(spec.num_heads),
      head_dim_(spec.head_dim),
      rms_norm_eps_(spec.rms_norm_eps) {
    runtime.assertOwnerThread();
    try {
        q_proj_ = this->bind_child(
            "q_proj", std::make_shared<Gemma4ClippableLinear>(
                          runtime, spec.hidden_size, spec.num_heads * spec.head_dim,
                          dtype, spec.use_clipped_linears));
        k_proj_ = this->bind_child(
            "k_proj", std::make_shared<Gemma4ClippableLinear>(
                          runtime, spec.hidden_size, spec.num_heads * spec.head_dim,
                          dtype, spec.use_clipped_linears));
        v_proj_ = this->bind_child(
            "v_proj", std::make_shared<Gemma4ClippableLinear>(
                          runtime, spec.hidden_size, spec.num_heads * spec.head_dim,
                          dtype, spec.use_clipped_linears));
        o_proj_ = this->bind_child(
            "o_proj", std::make_shared<Gemma4ClippableLinear>(
                          runtime, spec.num_heads * spec.head_dim, spec.hidden_size,
                          dtype, spec.use_clipped_linears));
        q_norm_ = this->bind_child(
            "q_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.head_dim, spec.rms_norm_eps, dtype));
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.head_dim, spec.rms_norm_eps, dtype));
        v_norm_weight_ = gemma4_make_ones(runtime, {spec.head_dim}, dtype);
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

void Gemma4VisionAttention::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    if (qkv_weight_ || pre_transpose) {
        return;
    }
    if (!q_proj_->has_same_input_bounds(*k_proj_) || !q_proj_->has_same_input_bounds(*v_proj_)) {
        return;
    }
    auto qw = q_proj_->weight();
    auto kw = k_proj_->weight();
    auto vw = v_proj_->weight();
    if (!qw || !kw || !vw || qw->ndim() != 2 || kw->ndim() != 2 || vw->ndim() != 2
        || qw->size(1) != kw->size(1) || qw->size(1) != vw->size(1)
        || qw->dtype() != kw->dtype() || qw->dtype() != vw->dtype()) {
        return;
    }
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

infinilm::runtime::Tensor Gemma4VisionAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &cs_x,
    const infinilm::runtime::Tensor &cs_y,
    const infinilm::runtime::Tensor &rope_pos,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    const size_t patches = hidden_states->size(0);
    infinilm::runtime::Tensor q, k, v;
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
            q = q_proj_->clamp_output(runtime, q_s)->view({patches, num_heads_, head_dim_});
        } else {
            q = q_s->as_strided({patches, num_heads_, head_dim_}, {row_stride, hd_stride, 1});
        }
        if (k_proj_->has_output_bounds()) {
            k = k_proj_->clamp_output(runtime, k_s)->view({patches, num_heads_, head_dim_});
        } else {
            k = k_s->as_strided({patches, num_heads_, head_dim_}, {row_stride, hd_stride, 1});
        }
        if (v_proj_->has_output_bounds()) {
            v = v_proj_->clamp_output(runtime, v_s)->view({patches, num_heads_, head_dim_});
        } else {
            v = v_s->as_strided({patches, num_heads_, head_dim_}, {row_stride, hd_stride, 1});
        }
    } else if (q_proj_->has_same_input_bounds(*k_proj_) && q_proj_->has_same_input_bounds(*v_proj_)) {
        auto clamped = q_proj_->clamp_input(runtime, hidden_states);
        q = q_proj_->forward_preclamped(runtime, clamped)->view({patches, num_heads_, head_dim_});
        k = k_proj_->forward_preclamped(runtime, clamped)->view({patches, num_heads_, head_dim_});
        v = v_proj_->forward_preclamped(runtime, clamped)->view({patches, num_heads_, head_dim_});
    } else {
        q = q_proj_->forward(runtime, hidden_states)->view({patches, num_heads_, head_dim_});
        k = k_proj_->forward(runtime, hidden_states)->view({patches, num_heads_, head_dim_});
        v = v_proj_->forward(runtime, hidden_states)->view({patches, num_heads_, head_dim_});
    }
    auto [q_normed, k_normed] = gemma4_fused_qk_rms_norm(
        runtime, q, k, q_norm_->weight(), k_norm_->weight(), static_cast<float>(rms_norm_eps_));
    q = q_normed;
    k = k_normed;
    v = gemma4_rms_norm_3d(runtime, v, v_norm_weight_, static_cast<float>(rms_norm_eps_));
    // Axial 2D RoPE on Q and K simultaneously in 2 in-place RotaryEmbedding launches.
    const int64_t seg_dim = static_cast<int64_t>(head_dim_ / 2);
    gemma4_op_checked("VisionRoPEX", [&] {
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
            rope_pos, q, std::optional<infinilm::runtime::Tensor>{k}, cs_x,
            static_cast<int64_t>(head_dim_), true, static_cast<int64_t>(0), false);
    });
    gemma4_op_checked("VisionRoPEY", [&] {
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, infini::ops::RotaryEmbedding::DefaultConfig(runtime.device().type()),
            rope_pos, q, std::optional<infinilm::runtime::Tensor>{k}, cs_y,
            static_cast<int64_t>(head_dim_), true, seg_dim, false);
    });
    // Bidirectional vision attention: head_dim is 64 (E2B/E4B) or 72
    // (26B/31B), both supported by flash-attn's varlen kernel. Flash attention
    // avoids materializing [heads, patches, patches] score tensors.
    auto attn_out = infinilm::runtime::Tensor::empty(
        runtime, {patches, num_heads_, head_dim_}, q->dtype());
    gemma4_op_checked("VisionFlashAttn", [&] {
        infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::FlashAttnVarlenFunc::DefaultConfig(runtime.device().type()),
            q, k, v, cu_seqlens, cu_seqlens,
            std::optional<infinilm::runtime::Tensor>{},
            std::optional<infinilm::runtime::Tensor>{},
            static_cast<int64_t>(patches), static_cast<int64_t>(patches),
            0.0, std::optional<double>{1.0}, false,
            std::vector<int64_t>{-1, -1}, 0.0, false, false,
            attn_out, std::optional<infinilm::runtime::Tensor>{},
            std::optional<infinilm::runtime::Tensor>{});
    });
    auto merged = attn_out->view({patches, num_heads_ * head_dim_});
    return o_proj_->forward(runtime, merged);
}

Gemma4VisionMLP::Gemma4VisionMLP(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionSpec &spec,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    try {
        gate_proj_ = this->bind_child(
            "gate_proj", std::make_shared<Gemma4ClippableLinear>(
                             runtime, spec.hidden_size, spec.intermediate_size, dtype,
                             spec.use_clipped_linears));
        up_proj_ = this->bind_child(
            "up_proj", std::make_shared<Gemma4ClippableLinear>(
                           runtime, spec.hidden_size, spec.intermediate_size, dtype,
                           spec.use_clipped_linears));
        down_proj_ = this->bind_child(
            "down_proj", std::make_shared<Gemma4ClippableLinear>(
                             runtime, spec.intermediate_size, spec.hidden_size, dtype,
                             spec.use_clipped_linears));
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

void Gemma4VisionMLP::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool pre_transpose) {
    if (gate_up_weight_ || pre_transpose) {
        return;
    }
    if (!gate_proj_->has_same_input_bounds(*up_proj_)) {
        return;
    }
    auto gw = gate_proj_->weight();
    auto uw = up_proj_->weight();
    if (!gw || !uw || gw->ndim() != 2 || uw->ndim() != 2
        || gw->size(0) != uw->size(0) || gw->size(1) != uw->size(1)
        || gw->dtype() != uw->dtype()) {
        return;
    }
    const size_t inter = gw->size(0), in_d = gw->size(1);
    auto merged = infinilm::runtime::Tensor::empty_parameter(
        runtime, {2 * inter, in_d}, gw->dtype());
    merged->narrow({{0, 0, inter}})->copy_from(runtime, gw);
    merged->narrow({{0, inter, inter}})->copy_from(runtime, uw);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    gate_up_weight_ = std::move(merged);
    gate_proj_->release_linear();
    up_proj_->release_linear();
}

infinilm::runtime::Tensor Gemma4VisionMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    infinilm::runtime::Tensor activated;
    if (gate_up_weight_) {
        auto clamped = gate_proj_->clamp_input(runtime, hidden_states);
        auto gu = infinilm::layers::linear::dense_projection(
            runtime, clamped, gate_up_weight_,
            std::optional<infinilm::runtime::Tensor>{}, 1.0f,
            std::optional<infinilm::runtime::DataType>{}, false,
            infinilm::runtime::Tensor{});
        if (!gate_proj_->has_output_bounds() && !up_proj_->has_output_bounds()) {
            activated = gemma4_gelu_tanh_and_mul(runtime, gu);
        } else {
            const size_t inter = gu->size(1) / 2;
            auto gate = gate_proj_->clamp_output(runtime, gu->narrow({{1, 0, inter}}));
            auto up = up_proj_->clamp_output(runtime, gu->narrow({{1, inter, inter}}));
            activated = gemma4_gelu_tanh_and_mul(runtime, gate, up);
        }
    } else if (gate_proj_->has_same_input_bounds(*up_proj_)) {
        auto clamped = gate_proj_->clamp_input(runtime, hidden_states);
        auto gate = gate_proj_->forward_preclamped(runtime, clamped);
        auto up = up_proj_->forward_preclamped(runtime, clamped);
        activated = gemma4_gelu_tanh_and_mul(runtime, gate, up);
    } else {
        auto gate = gate_proj_->forward(runtime, hidden_states);
        auto up = up_proj_->forward(runtime, hidden_states);
        activated = gemma4_gelu_tanh_and_mul(runtime, gate, up);
    }
    return down_proj_->forward(runtime, activated);
}

Gemma4VisionEncoderLayer::Gemma4VisionEncoderLayer(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionSpec &spec,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    try {
        input_layernorm_ = this->bind_child(
            "input_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        post_attention_layernorm_ = this->bind_child(
            "post_attention_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        pre_feedforward_layernorm_ = this->bind_child(
            "pre_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        post_feedforward_layernorm_ = this->bind_child(
            "post_feedforward_layernorm",
            std::make_shared<infinilm::layers::RMSNorm>(
                runtime, spec.hidden_size, spec.rms_norm_eps, dtype));
        self_attn_ = this->bind_child(
            "self_attn", std::make_shared<Gemma4VisionAttention>(runtime, spec, dtype));
        mlp_ = this->bind_child(
            "mlp", std::make_shared<Gemma4VisionMLP>(runtime, spec, dtype));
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

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
Gemma4VisionEncoderLayer::forward_fused(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &prev_residual,
    const infinilm::runtime::Tensor &cs_x,
    const infinilm::runtime::Tensor &cs_y,
    const infinilm::runtime::Tensor &rope_pos,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    infinilm::runtime::Tensor residual;
    infinilm::runtime::Tensor h;
    if (prev_residual) {
        residual = prev_residual;
        h = hidden_states;
        input_layernorm_->forward_inplace(runtime, h, residual);
    } else {
        residual = hidden_states;
        h = input_layernorm_->forward(runtime, residual);
    }
    h = self_attn_->forward(runtime, h, cs_x, cs_y, rope_pos, cu_seqlens);
    h = post_attention_layernorm_->forward(runtime, h);
    pre_feedforward_layernorm_->forward_inplace(runtime, h, residual);
    h = mlp_->forward(runtime, h);
    h = post_feedforward_layernorm_->forward(runtime, h);
    return {h, residual};
}

infinilm::runtime::Tensor Gemma4VisionEncoderLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &cs_x,
    const infinilm::runtime::Tensor &cs_y,
    const infinilm::runtime::Tensor &rope_pos,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    auto [h, residual] = forward_fused(
        runtime, hidden_states, infinilm::runtime::Tensor{}, cs_x, cs_y, rope_pos, cu_seqlens);
    return gemma4_add(runtime, residual, h);
}

Gemma4VisionEncoder::Gemma4VisionEncoder(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionSpec &spec,
    const infinilm::runtime::DataType &dtype) {
    runtime.assertOwnerThread();
    try {
        layers_.reserve(spec.num_layers);
        for (size_t i = 0; i < spec.num_layers; ++i) {
            layers_.push_back(this->bind_child(
                "layers." + std::to_string(i),
                std::make_shared<Gemma4VisionEncoderLayer>(runtime, spec, dtype)));
        }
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

infinilm::runtime::Tensor Gemma4VisionEncoder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &cs_x,
    const infinilm::runtime::Tensor &cs_y,
    const infinilm::runtime::Tensor &rope_pos,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    if (layers_.empty()) {
        return hidden_states;
    }
    auto h = hidden_states;
    infinilm::runtime::Tensor residual;
    for (const auto &layer : layers_) {
        auto [out_h, out_res] = layer->forward_fused(
            runtime, h, residual, cs_x, cs_y, rope_pos, cu_seqlens);
        h = std::move(out_h);
        residual = std::move(out_res);
    }
    return gemma4_add(runtime, residual, h);
}

Gemma4VisionTower::Gemma4VisionTower(
    infinilm::runtime::Runtime &runtime,
    const Gemma4VisionSpec &spec,
    const infinilm::runtime::DataType &dtype)
    : spec_(spec) {
    runtime.assertOwnerThread();
    try {
        patch_embedder_ = this->bind_child(
            "patch_embedder",
            std::make_shared<Gemma4VisionPatchEmbedder>(runtime, spec, dtype));
        // Vision encoder checkpoint path is vision_tower.encoder.layers.*
        encoder_ = std::make_shared<Gemma4VisionEncoder>(runtime, spec, dtype);
        this->bind_child("encoder", encoder_);
        if (spec.standardize) {
            std_bias_ = this->bind_weight(
                "std_bias", infinilm::weights::Weight(runtime, {spec.hidden_size}, dtype));
            std_scale_ = this->bind_weight(
                "std_scale", infinilm::weights::Weight(runtime, {spec.hidden_size}, dtype));
        }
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

infinilm::runtime::Tensor Gemma4VisionTower::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixels,
    const infinilm::runtime::Tensor &positions) const {
    if (!spec_.present) {
        throw std::runtime_error("Gemma4 vision tower is not configured");
    }
    if (positions->dtype() != infinilm::runtime::DataType::kInt64 || positions->ndim() != 2
        || positions->size(1) != 2) {
        throw std::invalid_argument("Gemma4 vision positions must be int64 [patches, 2]");
    }
    auto pos_bytes = download_contiguous(runtime, positions);
    const size_t patches = positions->size(0);
    std::vector<int64_t> pos_host(patches * 2);
    std::memcpy(pos_host.data(), pos_bytes.data(), pos_bytes.size());
    const size_t pool_k = spec_.pooling_kernel_size;
    const size_t k_sq = pool_k * pool_k;
    if (patches % k_sq != 0) {
        throw std::invalid_argument("Gemma4 vision patch count must be divisible by pooling area");
    }
    const auto pix_dtype = pixels->dtype();
    if (!cached_cs_x_ || cached_dtype_ != pix_dtype || cached_pos_host_ != pos_host) {
        std::vector<float> cs_x_host, cs_y_host;
        build_vision_rope_cos_sin(pos_host, spec_.head_dim, spec_.rope_theta, cs_x_host, cs_y_host);
        const size_t seg_dim = spec_.head_dim / 2;
        // Allocate cross-request caches with empty_parameter (direct device
        // allocation outside ReusableMemoryPool) so decode graph replays can
        // never alias or overwrite cached vision metadata.
        cached_cs_x_ = upload_bf16(runtime, cs_x_host, {patches, seg_dim}, true);
        cached_cs_y_ = upload_bf16(runtime, cs_y_host, {patches, seg_dim}, true);
        std::vector<int64_t> rope_pos_host(patches);
        for (size_t i = 0; i < patches; ++i) {
            rope_pos_host[i] = static_cast<int64_t>(i);
        }
        cached_rope_pos_ = upload_i64(runtime, rope_pos_host, {patches}, true);
        cached_cu_seqlens_ = upload_i32(runtime, {0, static_cast<int32_t>(patches)}, {2}, true);
        cached_pos_emb_ = gemma4_persist_tensor(
            runtime, patch_embedder_->compute_pos_emb(runtime, pos_host));

        const size_t out_tokens = patches / k_sq;
        int64_t max_x = 0;
        for (size_t i = 0; i < patches; ++i) {
            max_x = std::max<int64_t>(max_x, pos_host[2 * i]);
        }
        const int64_t grid_w = max_x + 1;
        const int64_t pool_cols = grid_w / static_cast<int64_t>(pool_k);
        std::vector<std::vector<int64_t>> groups(out_tokens);
        for (size_t i = 0; i < patches; ++i) {
            const int64_t x = std::max<int64_t>(0, pos_host[2 * i]);
            const int64_t y = std::max<int64_t>(0, pos_host[2 * i + 1]);
            const int64_t group = (x / static_cast<int64_t>(pool_k))
                                + pool_cols * (y / static_cast<int64_t>(pool_k));
            if (group < 0 || static_cast<size_t>(group) >= out_tokens) {
                throw std::runtime_error("Gemma4 vision pooling group out of range");
            }
            groups[static_cast<size_t>(group)].push_back(static_cast<int64_t>(i));
        }
        std::vector<int64_t> gather_idx;
        gather_idx.reserve(out_tokens * k_sq);
        for (size_t g = 0; g < out_tokens; ++g) {
            if (groups[g].size() != k_sq) {
                throw std::runtime_error("Gemma4 vision pooling group has unexpected size");
            }
            gather_idx.insert(gather_idx.end(), groups[g].begin(), groups[g].end());
        }
        cached_gather_idx_ = upload_i64(runtime, gather_idx, {out_tokens * k_sq}, true);
        cached_out_tokens_ = out_tokens;
        cached_pos_host_ = std::move(pos_host);
        cached_dtype_ = pix_dtype;
    }

    auto hidden = patch_embedder_->forward_with_pos_emb(runtime, pixels, cached_pos_emb_);
    hidden = encoder_->forward(
        runtime, hidden, cached_cs_x_, cached_cs_y_, cached_rope_pos_, cached_cu_seqlens_);

    const size_t out_tokens = cached_out_tokens_;
    auto gathered = gemma4_embedding(runtime, cached_gather_idx_, hidden)
                        ->view({out_tokens, k_sq, spec_.hidden_size});
    auto sum = infinilm::runtime::Tensor::empty(runtime, {out_tokens, spec_.hidden_size}, gathered->dtype());
    gemma4_op_checked("VisionPoolSum", [&] {
        infinilm::execution::submit<infini::ops::Sum>(
            runtime, infini::ops::Sum::DefaultConfig(runtime.device().type()),
            gathered, std::optional<std::vector<int64_t>>{std::vector<int64_t>{1}},
            false, std::optional<infini::ops::DataType>{}, sum);
    });
    auto pooled = gemma4_mul_scalar(
        runtime, sum, std::sqrt(static_cast<double>(spec_.hidden_size)) / static_cast<double>(k_sq));
    if (spec_.standardize) {
        pooled = gemma4_add_alpha(runtime, pooled, std_bias_, -1.0);
        pooled = gemma4_mul_tensor(runtime, pooled, std_scale_);
    }
    return pooled;
}

} // namespace infinilm::models::gemma4
