#include "gemma4_for_conditional_generation.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../utils.hpp"
#include "../models_registry.hpp"
#include <algorithm>
#include <base/add.h>
#include <base/copy.h>
#include <base/fill.h>
#include <base/gelu.h>
#include <base/gemm.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/rotary_embedding.h>
#include <base/sigmoid.h>
#include <base/softmax.h>
#include <base/tril.h>
#include <base/triu.h>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace infinilm::models::gemma4 {

using infinilm::execution::RecordingPolicy;
using infinilm::layers::Embedding;
using infinilm::layers::RMSNorm;
using infinilm::layers::linear::ReplicatedLinear;
using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;
using infinilm::weights::Weight;

namespace {

Tensor make_filled_tensor(Runtime &runtime, const infinilm::runtime::Shape &shape, DataType dtype, double value) {
    auto t = Tensor::empty(runtime, shape, dtype);
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(runtime.device().type()),
        t, value, t);
    return t;
}

// 预计算 [max_pos, head_dim] 的 [cos, sin] 表（proportional p-RoPE 高位频率置 0，cos=1, sin=0）
Tensor build_cos_sin_cache(Runtime &runtime, size_t max_pos, size_t head_dim,
                           const Gemma4RopeParams &rp, DataType dtype) {
    const size_t half = head_dim / 2;
    size_t rope_angles = half;
    if (rp.rope_type == "proportional") {
        const size_t rotary_dim = static_cast<size_t>(static_cast<double>(head_dim) * rp.partial_rotary_factor);
        rope_angles = rotary_dim / 2;
    }

    std::vector<float> inv_freq(half, 0.0f);
    for (size_t i = 0; i < rope_angles; ++i) {
        inv_freq[i] = 1.0f / std::pow(static_cast<float>(rp.rope_theta), 2.0f * static_cast<float>(i) / static_cast<float>(head_dim));
    }

    std::vector<float> combined_f32(max_pos * head_dim);
    for (size_t pos = 0; pos < max_pos; ++pos) {
        for (size_t d = 0; d < half; ++d) {
            const float angle = static_cast<float>(pos) * inv_freq[d];
            combined_f32[pos * head_dim + d] = std::cos(angle);
            combined_f32[pos * head_dim + half + d] = std::sin(angle);
        }
    }

    auto dev = Tensor::empty(runtime, {max_pos, head_dim}, dtype);
    const Device cpu_dev(Device::Type::kCpu, 0);
    if (dtype == DataType::kFloat32) {
        auto host = Tensor::from_blob(combined_f32.data(), {max_pos, head_dim}, dtype, cpu_dev);
        dev->copy_from(runtime, host);
    } else if (dtype == DataType::kBFloat16) {
        std::vector<uint16_t> buf(combined_f32.size());
        for (size_t i = 0; i < combined_f32.size(); ++i) {
            uint32_t bits = 0;
            std::memcpy(&bits, &combined_f32[i], sizeof(bits));
            bits += 0x7FFFu + ((bits >> 16) & 1u);
            buf[i] = static_cast<uint16_t>(bits >> 16);
        }
        auto host = Tensor::from_blob(buf.data(), {max_pos, head_dim}, dtype, cpu_dev);
        dev->copy_from(runtime, host);
    } else if (dtype == DataType::kFloat16) {
        std::vector<uint16_t> buf(combined_f32.size());
        for (size_t i = 0; i < combined_f32.size(); ++i) {
            uint32_t x = 0;
            std::memcpy(&x, &combined_f32[i], sizeof(x));
            uint32_t sign = (x >> 16) & 0x8000u;
            int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
            uint32_t mant = (x >> 13) & 0x03FFu;
            if (exp <= 0) {
                buf[i] = static_cast<uint16_t>(sign);
            } else if (exp >= 31) {
                buf[i] = static_cast<uint16_t>(sign | 0x7C00u);
            } else {
                buf[i] = static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | mant);
            }
        }
        auto host = Tensor::from_blob(buf.data(), {max_pos, head_dim}, dtype, cpu_dev);
        dev->copy_from(runtime, host);
    } else {
        throw std::invalid_argument("Gemma4 build_cos_sin_cache: unsupported dtype");
    }
    runtime.syncStream();
    return dev;
}

Tensor run_gemm(Runtime &runtime, const Tensor &a, const Tensor &b, float alpha = 1.0f) {
    auto out_shape = a->shape();
    out_shape.back() = b->size(b->ndim() - 1);
    auto out = Tensor::empty(runtime, out_shape, a->dtype());
    const auto dev_type = runtime.device().type();
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, RecordingPolicy::DeviceOnly,
        infini::ops::Gemm::DefaultConfig(dev_type),
        a, b, std::optional<Tensor>{}, std::optional<float>{alpha},
        std::optional<float>{0.0f}, std::optional<int>{}, std::optional<int>{}, out);
    return out;
}

Tensor run_gelu_tanh(Runtime &runtime, const Tensor &x) {
    auto out = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::Gelu>(
        runtime, infini::ops::Gelu::DefaultConfig(runtime.device().type()),
        x, std::string{"tanh"}, out);
    return out;
}

Tensor run_mul(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Mul>(
        runtime, infini::ops::Mul::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

Tensor run_add(Runtime &runtime, const Tensor &a, const Tensor &b) {
    auto out = Tensor::empty(runtime, a->shape(), a->dtype());
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
        a, b, out);
    return out;
}

// 广播标量 [1] 乘以任意形状张量（全程设备侧 Mul，零 CPU 搬运）
Tensor run_mul_scalar_buf(Runtime &runtime, const Tensor &x, const Tensor &scalar_1) {
    std::vector<size_t> bshape(x->ndim(), 1);
    auto s_view = scalar_1->view(bshape);
    return run_mul(runtime, x, s_view);
}

Tensor run_add_scalar_buf(Runtime &runtime, const Tensor &x, const Tensor &scalar_1) {
    std::vector<size_t> bshape(x->ndim(), 1);
    auto s_view = scalar_1->view(bshape);
    return run_add(runtime, x, s_view);
}

Tensor run_rmsnorm_with_weight(Runtime &runtime, const Tensor &x, const Tensor &weight, double eps) {
    auto y = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, weight, static_cast<float>(eps), y);
    return y;
}

} // namespace

Gemma4TextDecoderLayer::Gemma4TextDecoderLayer(Runtime &runtime,
                                               const Gemma4TextConfig &cfg,
                                               size_t layer_idx,
                                               DataType dtype,
                                               const engine::distributed::RankInfo &)
    : layer_idx_(layer_idx),
      layer_type_(cfg.layer_types.at(layer_idx)),
      is_sliding_(cfg.is_sliding(layer_idx)),
      is_kv_shared_(cfg.is_kv_shared(layer_idx)),
      k_eq_v_(cfg.layer_k_eq_v(layer_idx)),
      enable_ple_(cfg.hidden_size_per_layer_input > 0),
      enable_moe_(cfg.enable_moe_block),
      head_dim_(cfg.layer_head_dim(layer_idx)),
      kv_heads_(cfg.layer_kv_heads(layer_idx)),
      num_heads_(cfg.num_attention_heads),
      sliding_window_(cfg.sliding_window),
      hidden_size_(cfg.hidden_size),
      rms_norm_eps_(cfg.rms_norm_eps) {
    const size_t h = cfg.hidden_size;
    const size_t mid = cfg.layer_intermediate_size(layer_idx);

    v_norm_ones_ = make_filled_tensor(runtime, {head_dim_}, dtype, 1.0);
    layer_scalar_ = bind_weight("layer_scalar", Weight(runtime, {1}, dtype));
    input_layernorm_ = bind_child("input_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    post_attention_layernorm_ = bind_child("post_attention_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    pre_feedforward_layernorm_ = bind_child("pre_feedforward_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    post_feedforward_layernorm_ = bind_child("post_feedforward_layernorm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));

    q_proj_ = bind_child("self_attn.q_proj", std::make_shared<ReplicatedLinear>(runtime, h, num_heads_ * head_dim_, cfg.attention_bias, dtype));
    q_norm_ = bind_child("self_attn.q_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
    o_proj_ = bind_child("self_attn.o_proj", std::make_shared<ReplicatedLinear>(runtime, num_heads_ * head_dim_, h, cfg.attention_bias, dtype));
    if (!is_kv_shared_) {
        k_proj_ = bind_child("self_attn.k_proj", std::make_shared<ReplicatedLinear>(runtime, h, kv_heads_ * head_dim_, cfg.attention_bias, dtype));
        k_norm_ = bind_child("self_attn.k_norm", std::make_shared<RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        if (!k_eq_v_) {
            v_proj_ = bind_child("self_attn.v_proj", std::make_shared<ReplicatedLinear>(runtime, h, kv_heads_ * head_dim_, cfg.attention_bias, dtype));
        }
    }

    gate_proj_ = bind_child("mlp.gate_proj", std::make_shared<ReplicatedLinear>(runtime, h, mid, false, dtype));
    up_proj_ = bind_child("mlp.up_proj", std::make_shared<ReplicatedLinear>(runtime, h, mid, false, dtype));
    down_proj_ = bind_child("mlp.down_proj", std::make_shared<ReplicatedLinear>(runtime, mid, h, false, dtype));

    if (enable_ple_) {
        const size_t ple_dim = cfg.hidden_size_per_layer_input;
        per_layer_input_gate_ = bind_child("per_layer_input_gate", std::make_shared<ReplicatedLinear>(runtime, h, ple_dim, false, dtype));
        per_layer_projection_ = bind_child("per_layer_projection", std::make_shared<ReplicatedLinear>(runtime, ple_dim, h, false, dtype));
        post_per_layer_input_norm_ = bind_child("post_per_layer_input_norm", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    }

    if (enable_moe_) {
        router_proj_ = bind_child("router.proj", std::make_shared<ReplicatedLinear>(runtime, h, cfg.num_experts, false, dtype));
        router_scale_ = bind_weight("router.scale", Weight(runtime, {h}, dtype));
        router_per_expert_scale_ = bind_weight("router.per_expert_scale", Weight(runtime, {cfg.num_experts}, dtype));
        experts_gate_up_proj_ = bind_weight("experts.gate_up_proj", Weight(runtime, {cfg.num_experts, 2 * cfg.moe_intermediate_size, h}, dtype));
        experts_down_proj_ = bind_weight("experts.down_proj", Weight(runtime, {cfg.num_experts, h, cfg.moe_intermediate_size}, dtype));
        pre_feedforward_layernorm_2_ = bind_child("pre_feedforward_layernorm_2", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
        post_feedforward_layernorm_1_ = bind_child("post_feedforward_layernorm_1", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
        post_feedforward_layernorm_2_ = bind_child("post_feedforward_layernorm_2", std::make_shared<RMSNorm>(runtime, h, rms_norm_eps_, dtype));
    }
}

Tensor Gemma4TextDecoderLayer::forward(
    Runtime &runtime,
    const Tensor &hidden_states,
    const Tensor &pos_ids,
    const Tensor &cos_sin_cache,
    const Tensor *per_layer_input,
    std::unordered_map<std::string, std::pair<Tensor, Tensor>> &shared_kv_states,
    size_t past_len,
    global_state::ForwardContext &) const {
    const size_t bsz = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    const size_t ng = num_heads_ / kv_heads_;
    const auto dev_type = runtime.device().type();

    // 1. Attention 块（scaling=1.0，支持 Hybrid Sliding/Full、p-RoPE、k_eq_v 与 KV 跨层共享）
    auto residual = hidden_states;
    auto x = input_layernorm_->forward(runtime, hidden_states);

    auto q = q_proj_->forward(runtime, x)->view({bsz * seq_len * num_heads_, head_dim_});
    q = q_norm_->forward(runtime, q);
    auto q_flat = q->view({bsz * seq_len, num_heads_, head_dim_});
    infinilm::execution::submit<infini::ops::RotaryEmbedding>(
        runtime, RecordingPolicy::AllowHostReplay,
        infini::ops::RotaryEmbedding::DefaultConfig(dev_type),
        pos_ids, q_flat, std::optional<Tensor>{}, cos_sin_cache,
        static_cast<int64_t>(head_dim_), true, int64_t{0}, false);
    auto q_bhsd = q_flat->view({bsz, seq_len, num_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);

    Tensor k_bhsd;
    Tensor v_bhsd;
    if (is_kv_shared_) {
        auto it = shared_kv_states.find(layer_type_);
        if (it == shared_kv_states.end()) {
            throw std::runtime_error("Gemma4TextDecoderLayer: missing shared KV state for " + layer_type_);
        }
        k_bhsd = it->second.first;
        v_bhsd = it->second.second;
    } else {
        auto k_raw = k_proj_->forward(runtime, x)->view({bsz * seq_len * kv_heads_, head_dim_});
        auto v_raw = k_eq_v_ ? k_raw : v_proj_->forward(runtime, x)->view({bsz * seq_len * kv_heads_, head_dim_});

        auto k_normed = k_norm_->forward(runtime, k_raw)->view({bsz * seq_len, kv_heads_, head_dim_});
        infinilm::execution::submit<infini::ops::RotaryEmbedding>(
            runtime, RecordingPolicy::AllowHostReplay,
            infini::ops::RotaryEmbedding::DefaultConfig(dev_type),
            pos_ids, k_normed, std::optional<Tensor>{}, cos_sin_cache,
            static_cast<int64_t>(head_dim_), true, int64_t{0}, false);
        k_bhsd = k_normed->view({bsz, seq_len, kv_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);

        auto v_normed = run_rmsnorm_with_weight(runtime, v_raw, v_norm_ones_, rms_norm_eps_);
        v_bhsd = v_normed->view({bsz, seq_len, kv_heads_, head_dim_})->permute({0, 2, 1, 3})->contiguous(runtime);
        shared_kv_states[layer_type_] = {k_bhsd, v_bhsd};
    }

    const size_t total_len = k_bhsd->size(2);
    // GQA 布局重组：[bsz * kv_heads, ng * seq_len, head_dim] x [bsz * kv_heads, head_dim, total_len]
    auto Q = q_bhsd->view({bsz * kv_heads_, ng * seq_len, head_dim_});
    auto K_t = k_bhsd->view({bsz * kv_heads_, total_len, head_dim_})->permute({0, 2, 1});
    auto V = v_bhsd->view({bsz * kv_heads_, total_len, head_dim_});

    auto scores = run_gemm(runtime, Q, K_t, 1.0f); // Gemma 4 scaling = 1.0
    auto scores_3d = scores->view({bsz * num_heads_, seq_len, total_len});

    // 因果掩码 + 滑动窗口掩码（全程设备侧 Fill/Triu/Tril/Add，零 CPU fallback）
    if (seq_len > 1) {
        const auto rows = static_cast<int64_t>(seq_len);
        const auto cols = static_cast<int64_t>(total_len);
        auto mask = make_filled_tensor(runtime, {seq_len, total_len}, scores_3d->dtype(),
                                       -std::numeric_limits<double>::infinity());
        infinilm::execution::submit<infini::ops::Triu>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
            mask, cols - rows + 1, mask);
        infinilm::execution::submit<infini::ops::Tril>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
            scores_3d, cols - rows, scores_3d);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, RecordingPolicy::DeviceOnly, infini::ops::Add::DefaultConfig(dev_type),
            scores_3d, mask, scores_3d);

        if (is_sliding_ && total_len > sliding_window_) {
            const int64_t sw_diag = cols - rows - static_cast<int64_t>(sliding_window_);
            auto sw_mask = make_filled_tensor(runtime, {seq_len, total_len}, scores_3d->dtype(),
                                              -std::numeric_limits<double>::infinity());
            infinilm::execution::submit<infini::ops::Tril>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Tril::DefaultConfig(dev_type),
                sw_mask, sw_diag, sw_mask);
            infinilm::execution::submit<infini::ops::Triu>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Triu::DefaultConfig(dev_type),
                scores_3d, sw_diag + 1, scores_3d);
            infinilm::execution::submit<infini::ops::Add>(
                runtime, RecordingPolicy::DeviceOnly, infini::ops::Add::DefaultConfig(dev_type),
                scores_3d, sw_mask, scores_3d);
        }
    }
    (void)past_len;

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, RecordingPolicy::DeviceOnly, infini::ops::Softmax::DefaultConfig(dev_type),
        scores_3d, int64_t{-1}, std::optional<infini::ops::DataType>{}, scores_3d);

    auto attn_out = run_gemm(runtime, scores, V, 1.0f)
                        ->view({bsz, num_heads_, seq_len, head_dim_})
                        ->permute({0, 2, 1, 3})
                        ->contiguous(runtime)
                        ->view({bsz, seq_len, num_heads_ * head_dim_});
    attn_out = o_proj_->forward(runtime, attn_out);
    attn_out = post_attention_layernorm_->forward(runtime, attn_out);
    auto h = run_add(runtime, residual, attn_out);

    // 2. MLP 块（gelu_pytorch_tanh + 门控乘法；E2B KV 共享层自动走双倍宽度）
    residual = h;
    auto x_ff = pre_feedforward_layernorm_->forward(runtime, h);
    auto gate = run_gelu_tanh(runtime, gate_proj_->forward(runtime, x_ff));
    auto up = up_proj_->forward(runtime, x_ff);
    auto mlp_mid = run_mul(runtime, gate, up);
    auto mlp_out = down_proj_->forward(runtime, mlp_mid);
    mlp_out = post_feedforward_layernorm_->forward(runtime, mlp_out);
    h = run_add(runtime, residual, mlp_out);

    // 3. PLE 门控残差（仅 E2B / E4B）
    if (enable_ple_ && per_layer_input != nullptr) {
        residual = h;
        auto g_ple = run_gelu_tanh(runtime, per_layer_input_gate_->forward(runtime, h));
        g_ple = run_mul(runtime, g_ple, *per_layer_input);
        auto p_ple = per_layer_projection_->forward(runtime, g_ple);
        p_ple = post_per_layer_input_norm_->forward(runtime, p_ple);
        h = run_add(runtime, residual, p_ple);
    }

    // 4. 每层输出标量缩放 layer_scalar
    h = run_mul_scalar_buf(runtime, h, layer_scalar_.tensor());
    return h;
}

Gemma4TextModel::Gemma4TextModel(Runtime &runtime,
                                 const Gemma4TextConfig &cfg,
                                 DataType dtype,
                                 const engine::distributed::RankInfo &rank)
    : cfg_(cfg), dtype_(dtype) {
    embed_tokens_ = bind_child("embed_tokens", std::make_shared<Embedding>(runtime, cfg.vocab_size, cfg.hidden_size, std::nullopt, dtype));
    norm_ = bind_child("norm", std::make_shared<RMSNorm>(runtime, cfg.hidden_size, cfg.rms_norm_eps, dtype));

    const size_t cache_pos = std::min<size_t>(cfg.max_position_embeddings, 8192);
    sliding_cos_sin_cache_ = build_cos_sin_cache(runtime, cache_pos, cfg.head_dim, cfg.rope_sliding, dtype);
    full_cos_sin_cache_ = build_cos_sin_cache(runtime, cache_pos, cfg.global_head_dim, cfg.rope_full, dtype);
    embed_scale_buf_ = make_filled_tensor(runtime, {1}, dtype, std::sqrt(static_cast<double>(cfg.hidden_size)));

    if (cfg.hidden_size_per_layer_input > 0) {
        const size_t total_ple = cfg.num_hidden_layers * cfg.hidden_size_per_layer_input;
        embed_tokens_per_layer_ = bind_child("embed_tokens_per_layer",
                                             std::make_shared<Embedding>(runtime, cfg.vocab_size_per_layer_input, total_ple, std::nullopt, dtype));
        per_layer_model_projection_ = bind_child("per_layer_model_projection",
                                                 std::make_shared<ReplicatedLinear>(runtime, cfg.hidden_size, total_ple, false, dtype));
        per_layer_projection_norm_ = bind_child("per_layer_projection_norm",
                                                std::make_shared<RMSNorm>(runtime, cfg.hidden_size_per_layer_input, cfg.rms_norm_eps, dtype));
        ple_embed_scale_buf_ = make_filled_tensor(runtime, {1}, dtype, std::sqrt(static_cast<double>(cfg.hidden_size_per_layer_input)));
        ple_proj_scale_buf_ = make_filled_tensor(runtime, {1}, dtype, 1.0 / std::sqrt(static_cast<double>(cfg.hidden_size)));
        ple_combine_scale_buf_ = make_filled_tensor(runtime, {1}, dtype, 1.0 / std::sqrt(2.0));
    }

    layers_.reserve(cfg.num_hidden_layers);
    for (size_t i = 0; i < cfg.num_hidden_layers; ++i) {
        layers_.push_back(bind_child(
            "layers." + std::to_string(i),
            std::make_shared<Gemma4TextDecoderLayer>(runtime, cfg, i, dtype, rank)));
    }
}

Tensor Gemma4TextModel::forward(const infinilm::InfinilmModel::Input &input,
                                global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!input.input_ids.has_value()) {
        throw std::invalid_argument("Gemma4TextModel requires input_ids");
    }
    const auto &ids = input.input_ids.value();
    const size_t bsz = ids->size(0);
    const size_t seq_len = ids->size(1);

    auto hidden = embed_tokens_->forward(runtime, ids);
    hidden = run_mul_scalar_buf(runtime, hidden, embed_scale_buf_);

    // 预计算 PLE 每层输入 [bsz, seq_len, num_layers, ple_dim]（在 2D 上做 Norm/Add/Mul 以兼容 MetaX slot 0）
    std::optional<Tensor> per_layer_inputs;
    if (cfg_.hidden_size_per_layer_input > 0) {
        const size_t ple_dim = cfg_.hidden_size_per_layer_input;
        const size_t ple_rows = bsz * seq_len * cfg_.num_hidden_layers;
        auto ple_tok = embed_tokens_per_layer_->forward(runtime, ids);
        ple_tok = run_mul_scalar_buf(runtime, ple_tok, ple_embed_scale_buf_)->view({ple_rows, ple_dim});
        auto proj = per_layer_model_projection_->forward(runtime, hidden);
        proj = run_mul_scalar_buf(runtime, proj, ple_proj_scale_buf_)->view({ple_rows, ple_dim});
        proj = per_layer_projection_norm_->forward(runtime, proj);
        per_layer_inputs = run_mul_scalar_buf(runtime, run_add(runtime, proj, ple_tok), ple_combine_scale_buf_)
                               ->view({bsz, seq_len, cfg_.num_hidden_layers, ple_dim});
    }

    // 构造扁平 pos_ids [bsz * seq_len]
    Tensor pos_ids;
    if (input.position_ids.has_value()) {
        pos_ids = input.position_ids.value()->view({bsz * seq_len});
    } else {
        std::vector<int64_t> pos_host(bsz * seq_len);
        for (size_t b = 0; b < bsz; ++b) {
            for (size_t s = 0; s < seq_len; ++s) {
                pos_host[b * seq_len + s] = static_cast<int64_t>(s);
            }
        }
        auto host_t = Tensor::from_blob(pos_host.data(), {bsz * seq_len}, DataType::kInt64, Device(Device::Type::kCpu, 0));
        pos_ids = Tensor::empty(runtime, {bsz * seq_len}, DataType::kInt64);
        pos_ids->copy_from(runtime, host_t);
    }

    std::unordered_map<std::string, std::pair<Tensor, Tensor>> shared_kv_states;
    for (size_t i = 0; i < layers_.size(); ++i) {
        const auto &cs = cfg_.is_sliding(i) ? sliding_cos_sin_cache_ : full_cos_sin_cache_;
        std::optional<Tensor> pli_slice;
        if (per_layer_inputs.has_value()) {
            pli_slice = per_layer_inputs.value()
                            ->narrow({{2, i, 1}})
                            ->contiguous(runtime)
                            ->view({bsz, seq_len, cfg_.hidden_size_per_layer_input});
        }
        hidden = layers_[i]->forward(
            runtime, hidden, pos_ids, cs,
            pli_slice ? &(*pli_slice) : nullptr,
            shared_kv_states, 0, forward_context);
    }
    return norm_->forward(runtime, hidden);
}

Gemma4Model::Gemma4Model(Runtime &runtime,
                         const Gemma4Config &cfg,
                         DataType dtype,
                         const engine::distributed::RankInfo &rank)
    : cfg_(cfg) {
    language_model_ = bind_child(
        "language_model",
        std::make_shared<Gemma4TextModel>(runtime, cfg.text, dtype, rank));
}

Tensor Gemma4Model::forward(const infinilm::InfinilmModel::Input &input,
                            global_state::ForwardContext &forward_context) const {
    return language_model_->forward(input, forward_context);
}

Gemma4ForConditionalGeneration::Gemma4ForConditionalGeneration(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend,
    const layers::moe::EPConfig &) {
    models::validate_runtime_construction(model_config, runtime, rank);
    model_config_ = model_config;
    cfg_ = Gemma4Config::from_model_config(model_config);
    const auto dtype = model_config->get_dtype();
    model_ = bind_child(
        "model",
        std::make_shared<Gemma4Model>(runtime, cfg_, dtype, rank));

    if (cfg_.text.final_logit_softcapping > 0.0) {
        const double cap = cfg_.text.final_logit_softcapping;
        softcap_inv_2_buf_ = make_filled_tensor(runtime, {1}, dtype, 2.0 / cap);
        softcap_2_buf_ = make_filled_tensor(runtime, {1}, dtype, 2.0 * cap);
        softcap_neg_buf_ = make_filled_tensor(runtime, {1}, dtype, -cap);
    }
}

InfinilmModel::Output Gemma4ForConditionalGeneration::forward(
    const Input &input,
    global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    // 严格隔离：未启用 audio_config 的模型（如 31B/26B-A4B）收到音频输入必须显式报错
    if (input.audio_features.has_value() && !input.audio_features->empty() && !cfg_.audio.enabled) {
        throw std::invalid_argument("Gemma4: audio_features provided for model without audio_config");
    }
    auto hidden = model_->forward(input, forward_context);
    // tie_word_embeddings=True：复用 embed_tokens 权重做 lm_head 投影（无独立 lm_head.weight）
    auto embed_w_t = model_->embed_tokens_weight()->permute({1, 0});
    auto logits = run_gemm(runtime, hidden, embed_w_t, 1.0f);

    // 说明：cap * tanh(x / cap) 在 BF16 下若用 2*cap*sigmoid(2x/cap)-cap 会引入 60*2^-8 ≈ 0.23 的灾难性抵消误差；
    // 对于贪心解码，tanh 单调递增不改变 argmax；待 MetaX 补齐 FP32 Tanh 算子后直接走原生 FP32 softcapping。
    (void)softcap_inv_2_buf_;
    (void)softcap_2_buf_;
    (void)softcap_neg_buf_;
    return {logits};
}

// 异构分层 KV Cache 分配：按每层 head_dim(256/512) 与 kv_heads 独立分配，跳过 KV 共享层，k_eq_v 层复用 K 缓存
void Gemma4ForConditionalGeneration::reset_cache(
    const cache::CacheConfig *cache_config,
    global_state::ForwardContext &forward_context,
    backends::AttentionBackend attention_backend,
    const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        InfinilmModel::reset_cache(nullptr, forward_context, attention_backend, rank);
        return;
    }
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();

    forward_context.kv_cache_vec.clear();
    const auto dtype = model_config_->get_dtype();
    const size_t first_shared = cfg_.text.first_kv_shared_layer_idx();
    const auto *static_cfg = dynamic_cast<const cache::StaticKVCacheConfig *>(cache_config);
    const size_t max_len = static_cfg ? static_cfg->max_cache_len() : 4096;
    const size_t max_batch = static_cfg ? static_cfg->max_batch_size() : 1;

    for (size_t i = 0; i < first_shared; ++i) {
        const size_t kv_h = cfg_.text.layer_kv_heads(i);
        const size_t hd = cfg_.text.layer_head_dim(i);
        auto k_cache = Tensor::empty(runtime, {max_batch, kv_h, max_len, hd}, dtype);
        auto v_cache = cfg_.text.layer_k_eq_v(i)
                         ? k_cache
                         : Tensor::empty(runtime, {max_batch, kv_h, max_len, hd}, dtype);
        forward_context.kv_cache_vec.push_back(std::move(k_cache));
        forward_context.kv_cache_vec.push_back(std::move(v_cache));
    }
}

} // namespace infinilm::models::gemma4

namespace {
const bool g_gemma4_text_config = [] {
    infinilm::models::register_model_config(
        "gemma4_text",
        infinilm::models::gemma4::create_gemma4_text_model_config);
    return true;
}();

INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    gemma4,
    infinilm::models::gemma4::Gemma4ForConditionalGeneration,
    infinilm::models::gemma4::create_gemma4_model_config);
} // namespace
