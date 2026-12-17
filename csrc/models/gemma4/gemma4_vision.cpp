#include "gemma4_vision.hpp"

#include "../../models/models_registry.hpp"

#include <base/flash_attn_varlen_func.h>
#include <algorithm>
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

infinilm::runtime::Tensor Gemma4ClippableLinear::forward(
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
    auto out = linear_->forward(runtime, x);
    if (use_clipped_linears_) {
        if (std::isfinite(output_min_) || std::isfinite(output_max_)) {
            const double lo = std::isfinite(output_min_) ? output_min_ : -std::numeric_limits<double>::max();
            const double hi = std::isfinite(output_max_) ? output_max_ : std::numeric_limits<double>::max();
            out = gemma4_clamp_scalar(runtime, out, lo, hi);
        }
    }
    return out;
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

infinilm::runtime::Tensor Gemma4VisionPatchEmbedder::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &pixels,
    const std::vector<int64_t> &positions) const {
    const size_t patches = pixels->size(0);
    if (positions.size() != patches * 2) {
        throw std::invalid_argument("Gemma4 vision positions shape mismatch");
    }
    std::vector<int64_t> xs(patches);
    std::vector<int64_t> ys(patches);
    for (size_t i = 0; i < patches; ++i) {
        xs[i] = std::max<int64_t>(0, positions[2 * i]);
        ys[i] = std::max<int64_t>(0, positions[2 * i + 1]);
    }
    auto x_dev = upload_i64(runtime, xs, {patches});
    auto y_dev = upload_i64(runtime, ys, {patches});
    auto table0 = position_embedding_table_->narrow({{0, 0, 1}})->squeeze(0)->contiguous(runtime);
    auto table1 = position_embedding_table_->narrow({{0, 1, 1}})->squeeze(0)->contiguous(runtime);
    auto x_emb = gemma4_embedding(runtime, x_dev, table0);
    auto y_emb = gemma4_embedding(runtime, y_dev, table1);
    auto pos_emb = gemma4_add(runtime, x_emb, y_emb);
    auto pixel_input = pixels;
    auto proj = input_proj_->forward(runtime, pixel_input);
    return gemma4_add(runtime, proj, pos_emb);
}

namespace {

infinilm::runtime::Tensor apply_vision_rope_segment(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &x,
    const infinilm::runtime::Tensor &cos_seg,
    const infinilm::runtime::Tensor &sin_seg) {
    const size_t patches = x->size(0);
    const size_t seg_dim = x->size(2);
    const size_t half = seg_dim / 2;
    auto cos3 = cos_seg->view({patches, 1, seg_dim});
    auto sin3 = sin_seg->view({patches, 1, seg_dim});
    auto x1 = x->narrow({{2, 0, half}})->contiguous(runtime);
    auto x2 = x->narrow({{2, half, half}})->contiguous(runtime);
    auto neg_x2 = gemma4_mul_scalar(runtime, x2, -1.0);
    auto rotated = gemma4_cat(runtime, {neg_x2, x1}, -1);
    auto a = gemma4_mul_tensor(runtime, x, cos3);
    auto b = gemma4_mul_tensor(runtime, rotated, sin3);
    return gemma4_add(runtime, a, b);
}

infinilm::runtime::Tensor apply_vision_rope(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q,
    const infinilm::runtime::Tensor &cos,
    const infinilm::runtime::Tensor &sin) {
    const size_t dim = q->size(2);
    if (dim % 2 != 0) {
        throw std::invalid_argument("Gemma4 vision RoPE requires even head dimension");
    }
    // Axial 2D RoPE applies one rotary half to x positions and one to y
    // positions (H-H-W-W frequency layout), matching HF's
    // apply_multidimensional_rope(x, cos, sin, position_ids[..., 2]).
    const size_t seg_dim = dim / 2;
    auto q_half0 = q->narrow({{2, 0, seg_dim}})->contiguous(runtime);
    auto q_half1 = q->narrow({{2, seg_dim, seg_dim}})->contiguous(runtime);
    auto cos_half0 = cos->narrow({{1, 0, seg_dim}})->contiguous(runtime);
    auto cos_half1 = cos->narrow({{1, seg_dim, seg_dim}})->contiguous(runtime);
    auto sin_half0 = sin->narrow({{1, 0, seg_dim}})->contiguous(runtime);
    auto sin_half1 = sin->narrow({{1, seg_dim, seg_dim}})->contiguous(runtime);
    auto out0 = apply_vision_rope_segment(runtime, q_half0, cos_half0, sin_half0);
    auto out1 = apply_vision_rope_segment(runtime, q_half1, cos_half1, sin_half1);
    return gemma4_cat(runtime, {out0, out1}, -1);
}

void build_vision_rope_cache(
    const std::vector<int64_t> &positions,
    size_t head_dim,
    double theta,
    std::vector<float> &cos,
    std::vector<float> &sin) {
    const size_t patches = positions.size() / 2;
    const size_t spatial_dim = head_dim / 2;
    const size_t inv_count = head_dim / 4;
    cos.resize(patches * head_dim);
    sin.resize(patches * head_dim);
    std::vector<double> inv_freq(inv_count);
    for (size_t j = 0; j < inv_count; ++j) {
        const double exponent = 2.0 * static_cast<double>(j) / static_cast<double>(spatial_dim);
        inv_freq[j] = 1.0 / std::pow(theta, exponent);
    }
    for (size_t p = 0; p < patches; ++p) {
        const double x = static_cast<double>(positions[2 * p]);
        const double y = static_cast<double>(positions[2 * p + 1]);
        for (size_t j = 0; j < inv_count; ++j) {
            const double cx = std::cos(x * inv_freq[j]);
            const double sx = std::sin(x * inv_freq[j]);
            const double cy = std::cos(y * inv_freq[j]);
            const double sy = std::sin(y * inv_freq[j]);
            const size_t base = p * head_dim;
            cos[base + j] = static_cast<float>(cx);
            cos[base + inv_count + j] = static_cast<float>(cx);
            cos[base + 2 * inv_count + j] = static_cast<float>(cy);
            cos[base + 3 * inv_count + j] = static_cast<float>(cy);
            sin[base + j] = static_cast<float>(sx);
            sin[base + inv_count + j] = static_cast<float>(sx);
            sin[base + 2 * inv_count + j] = static_cast<float>(sy);
            sin[base + 3 * inv_count + j] = static_cast<float>(sy);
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

infinilm::runtime::Tensor Gemma4VisionAttention::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &cos,
    const infinilm::runtime::Tensor &sin,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    const size_t patches = hidden_states->size(0);
    auto q = q_proj_->forward(runtime, hidden_states)->view({patches, num_heads_, head_dim_});
    auto k = k_proj_->forward(runtime, hidden_states)->view({patches, num_heads_, head_dim_});
    auto v = v_proj_->forward(runtime, hidden_states)->view({patches, num_heads_, head_dim_});
    q = gemma4_rms_norm_raw(runtime, q, q_norm_->weight(), static_cast<float>(rms_norm_eps_));
    k = gemma4_rms_norm_raw(runtime, k, k_norm_->weight(), static_cast<float>(rms_norm_eps_));
    v = gemma4_rms_norm_raw(runtime, v, v_norm_weight_, static_cast<float>(rms_norm_eps_));
    q = apply_vision_rope(runtime, q, cos, sin);
    k = apply_vision_rope(runtime, k, cos, sin);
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

infinilm::runtime::Tensor Gemma4VisionMLP::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    auto gate = gemma4_gelu_tanh(runtime, gate_proj_->forward(runtime, hidden_states));
    auto up = up_proj_->forward(runtime, hidden_states);
    auto activated = gemma4_mul_tensor(runtime, gate, up);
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

infinilm::runtime::Tensor Gemma4VisionEncoderLayer::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states,
    const infinilm::runtime::Tensor &cos,
    const infinilm::runtime::Tensor &sin,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    auto residual = hidden_states;
    auto h = input_layernorm_->forward(runtime, residual);
    h = self_attn_->forward(runtime, h, cos, sin, cu_seqlens);
    h = post_attention_layernorm_->forward(runtime, h);
    h = gemma4_add(runtime, residual, h);
    residual = h;
    h = pre_feedforward_layernorm_->forward(runtime, residual);
    h = mlp_->forward(runtime, h);
    h = post_feedforward_layernorm_->forward(runtime, h);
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
    const infinilm::runtime::Tensor &cos,
    const infinilm::runtime::Tensor &sin,
    const infinilm::runtime::Tensor &cu_seqlens) const {
    auto h = hidden_states;
    for (const auto &layer : layers_) {
        h = layer->forward(runtime, h, cos, sin, cu_seqlens);
    }
    return h;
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
    std::vector<float> cos_host, sin_host;
    build_vision_rope_cache(pos_host, spec_.head_dim, spec_.rope_theta, cos_host, sin_host);
    auto cos = upload_bf16(runtime, cos_host, {patches, spec_.head_dim});
    auto sin = upload_bf16(runtime, sin_host, {patches, spec_.head_dim});
    auto hidden = patch_embedder_->forward(runtime, pixels, pos_host);
    auto cu_seqlens = upload_i32(
        runtime, {0, static_cast<int32_t>(patches)}, {2});
    hidden = encoder_->forward(runtime, hidden, cos, sin, cu_seqlens);

    const size_t pool_k = spec_.pooling_kernel_size;
    const size_t k_sq = pool_k * pool_k;
    if (patches % k_sq != 0) {
        throw std::invalid_argument("Gemma4 vision patch count must be divisible by pooling area");
    }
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
    auto idx_dev = upload_i64(runtime, gather_idx, {out_tokens, pool_k, pool_k});
    auto gathered_idx = idx_dev->view({out_tokens * k_sq});
    auto gathered = gemma4_embedding(runtime, gathered_idx, hidden)->view({out_tokens, k_sq, spec_.hidden_size});
    infinilm::runtime::Tensor sum;
    for (size_t i = 0; i < k_sq; ++i) {
        auto part = gathered->narrow({{1, i, 1}})->squeeze(1)->contiguous(runtime);
        if (!sum) {
            sum = part;
        } else {
            sum = gemma4_add(runtime, sum, part);
        }
    }
    auto pooled = gemma4_mul_scalar(runtime, sum, 1.0 / static_cast<double>(k_sq));
    pooled = gemma4_mul_scalar(runtime, pooled, std::sqrt(static_cast<double>(spec_.hidden_size)));
    if (spec_.standardize) {
        auto neg_bias = gemma4_mul_scalar(runtime, std_bias_, -1.0);
        pooled = gemma4_add(runtime, pooled, neg_bias);
        pooled = gemma4_mul_tensor(runtime, pooled, std_scale_);
    }
    return pooled;
}

} // namespace infinilm::models::gemma4
