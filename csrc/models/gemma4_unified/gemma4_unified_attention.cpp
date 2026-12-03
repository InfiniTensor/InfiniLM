#include "gemma4_unified_attention.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/rotary_embedding/rope_scaling_configs.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../models_registry.hpp"

#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// Transformers' "proportional" RoPE keeps the rotation span at
// partial_rotary_factor * head_dim but derives the frequencies with head_dim in
// the denominator:
//   inv_freq[j] = theta ** (-2j / head_dim)
// The reusable RoPE implementation computes theta ** (-2j / rotary_dim), so a
// scaling factor of base_inv_freq ** (rotary_dim/head_dim - 1) yields the
// upstream frequencies without changing the shared RoPE component.
class ProportionalRopeScalingConfig final
    : public infinilm::layers::RopeScalingConfig {
public:
    ProportionalRopeScalingConfig(size_t rotary_dim, size_t head_dim)
        : exponent_(static_cast<double>(rotary_dim) / static_cast<double>(head_dim)
                    - 1.0) {}

    float get_freq_scale(size_t, size_t, float base_inv_freq) const override {
        return static_cast<float>(
            std::pow(static_cast<double>(base_inv_freq), exponent_));
    }

private:
    double exponent_;
};

template <class Fn>
auto with_stage(const char *stage, Fn &&fn) -> decltype(fn()) {
    try {
        return fn();
    } catch (const std::exception &error) {
        throw std::runtime_error(std::string(stage) + ": " + error.what());
    }
}

void validate_layer_index(size_t layer_idx, size_t layers) {
    if (layer_idx >= layers) {
        throw std::out_of_range("Gemma4UnifiedAttention layer index is out of range");
    }
}

// Transformers' proportional RoPE applies rotate_half over the full head:
//   out[i]       = x[i] * cos[i] - x[i + head_dim / 2] * sin[i]
//   out[i + h/2] = x[i + h/2] * cos[i] + x[i] * sin[i]
// with non-zero frequencies only for i < rotary_dim / 2. The shared RoPE
// rotates the first rotary_dim contiguous dimensions instead. With
// r = rotary_dim and h = head_dim, rearranging each head as
//   dst[0:r/2]       = x[0:r/2]
//   dst[r/2:r]       = x[h/2:h/2+r/2]
//   dst[r:h/2]       = x[r:h/2]
//   dst[h/2:h/2+r/2] = x[r/2:r]
//   dst[h/2+r/2:h]   = x[h/2+r/2:h]
// makes the shared GPT-NeoX pairing act on the same dimension pairs as
// Transformers. Q and K receive the same permutation, so their dot products
// (and therefore attention) are unchanged; V is left in the original layout.
Tensor permute_for_proportional_rope(Runtime &runtime, const Tensor &input,
                                     size_t head_dim, size_t rotary_dim) {
    if (head_dim % 2 != 0 || rotary_dim == 0 || rotary_dim % 2 != 0
        || rotary_dim >= head_dim) {
        throw std::invalid_argument(
            "Gemma4Unified proportional RoPE geometry is invalid");
    }
    const size_t rotated = rotary_dim / 2;
    const size_t half = head_dim / 2;
    if (rotary_dim > half) {
        throw std::invalid_argument(
            "Gemma4Unified proportional RoPE layout requires rotary_dim <= "
            "head_dim / 2");
    }

    auto output = Tensor::empty(runtime, input->shape(), input->dtype());
    const auto last = input->ndim() - 1;
    auto copy_block = [&](size_t dst_start, size_t src_start, size_t length) {
        if (length == 0) {
            return;
        }
        auto dst = output->narrow({{last, dst_start, length}});
        auto src = input->narrow({{last, src_start, length}});
        infinilm::execution::submit<infini::ops::Copy>(
            runtime, infini::ops::Copy::DefaultConfig(runtime.device().type()),
            src, false, dst);
    };
    copy_block(0, 0, rotated);
    copy_block(rotated, half, rotated);
    copy_block(rotary_dim, rotary_dim, half - rotary_dim);
    copy_block(half, rotated, rotated);
    copy_block(half + rotated, half + rotated,
               head_dim - half - rotated);
    return output;
}

} // namespace

Gemma4UnifiedAttention::Gemma4UnifiedAttention(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    ::infinilm::backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config) {
    (void)ep_config;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    if (rank_info.tp_size != 1 || rank_info.pp_size != 1) {
        throw std::invalid_argument(
            "Gemma4Unified text attention currently supports tp=1, pp=1 only");
    }
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "Gemma4Unified text attention currently supports the static cache backend only");
    }

    const auto text_spec = parse_gemma4_unified_text_spec(*model_config);
    validate_layer_index(layer_idx, text_spec.layers.size());
    spec_ = text_spec.layers.at(layer_idx);
    dtype_ = text_spec.dtype;
    rms_norm_eps_ = text_spec.rms_norm_eps;
    num_attention_heads_ = text_spec.num_attention_heads;
    layer_idx_ = layer_idx;
    construction_owner_ = &runtime;

    const size_t hidden_size = text_spec.hidden_size;
    const size_t q_width = num_attention_heads_ * spec_.head_dim;
    const size_t kv_width = spec_.num_key_value_heads * spec_.head_dim;

    try {
        q_proj_ = std::make_shared<infinilm::nn::Linear>(
            runtime, hidden_size, q_width, false, dtype_);
        this->bind_child("q_proj", q_proj_);
        k_proj_ = std::make_shared<infinilm::nn::Linear>(
            runtime, hidden_size, kv_width, false, dtype_);
        this->bind_child("k_proj", k_proj_);
        if (!spec_.attention_k_eq_v) {
            v_proj_ = std::make_shared<infinilm::nn::Linear>(
                runtime, hidden_size, kv_width, false, dtype_);
            this->bind_child("v_proj", v_proj_);
        }
        o_proj_ = std::make_shared<infinilm::nn::Linear>(
            runtime, q_width, hidden_size, false, dtype_);
        this->bind_child("o_proj", o_proj_);

        q_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec_.head_dim, rms_norm_eps_, dtype_);
        this->bind_child("q_norm", q_norm_);
        k_norm_ = std::make_shared<infinilm::layers::RMSNorm>(
            runtime, spec_.head_dim, rms_norm_eps_, dtype_);
        this->bind_child("k_norm", k_norm_);

        v_norm_weight_ = infinilm::runtime::Tensor::empty(
            runtime, {spec_.head_dim}, dtype_);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(runtime.device().type()),
            v_norm_weight_, 1.0, v_norm_weight_);

        std::shared_ptr<infinilm::layers::RopeScalingConfig> rope_scaling;
        if (spec_.proportional_rope) {
            rope_scaling = std::make_shared<ProportionalRopeScalingConfig>(
                spec_.rotary_dim, spec_.head_dim);
        }
        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(
            runtime, model_config, spec_.head_dim, spec_.rotary_dim,
            text_spec.max_position_embeddings, spec_.rope_theta,
            infinilm::layers::RoPE::Algo::GPT_NEOX, dtype_, runtime.device(),
            std::move(rope_scaling), std::nullopt, false);

        std::vector<int64_t> window;
        if (spec_.window_left >= 0) {
            window = {spec_.window_left, 0};
        } else {
            window = {-1, -1};
        }
        attention_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, spec_.head_dim, 1.0f,
            spec_.num_key_value_heads, layer_idx_, infinilm::runtime::Tensor{},
            infinilm::runtime::Tensor{}, attention_backend,
            model_config->get_kv_quant_scheme(), std::move(window));
        if (runtime.device().type()
            != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type()
            != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::unit_rms_norm(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &input) const {
    auto output = infinilm::runtime::Tensor::empty(runtime, input->shape(),
                                                   input->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        input, v_norm_weight_, static_cast<float>(rms_norm_eps_), output);
    return output;
}

infinilm::runtime::Tensor Gemma4UnifiedAttention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    if (construction_owner_ == nullptr) {
        throw std::logic_error("Gemma4UnifiedAttention was not constructed");
    }
    construction_owner_->assertOwnerThread();
    if (forward_context.runtime != construction_owner_) {
        throw std::invalid_argument(
            "Gemma4UnifiedAttention forward Runtime differs from construction owner");
    }
    auto &runtime = forward_context.require_runtime();
    if (hidden_states->device() != runtime.device()) {
        throw std::invalid_argument(
            "Gemma4UnifiedAttention hidden states are on another device");
    }

    const size_t batch_size = hidden_states->size(0);
    const size_t seq_len = hidden_states->size(1);
    const size_t tokens = batch_size * seq_len;
    const size_t head_dim = spec_.head_dim;
    const size_t kv_heads = spec_.num_key_value_heads;

    auto hidden = hidden_states;
    auto query = with_stage("q_proj", [&] {
        return q_proj_->forward(runtime, hidden);
    });
    auto key = with_stage("k_proj", [&] {
        return k_proj_->forward(runtime, hidden);
    });
    infinilm::runtime::Tensor raw_value;
    if (spec_.attention_k_eq_v) {
        // Full-attention layers in Gemma4-Unified share the K projection:
        // K is normalized and rotated, while V is the unrotated K projection
        // passed through an unscaled RMSNorm.
        raw_value = key;
    } else {
        raw_value = with_stage("v_proj", [&] {
            return v_proj_->forward(runtime, hidden);
        });
    }

    auto query_flat = query->view({tokens, num_attention_heads_, head_dim});
    auto key_flat = key->view({tokens, kv_heads, head_dim});
    auto value_flat = raw_value->view({tokens, kv_heads, head_dim});

    auto query_normalized = with_stage("q_norm", [&] {
        return q_norm_->forward(runtime, query_flat);
    });
    auto key_normalized = with_stage("k_norm", [&] {
        return k_norm_->forward(runtime, key_flat);
    });
    auto value_normalized = with_stage("v_norm", [&] {
        return unit_rms_norm(runtime, value_flat);
    });

    auto query_heads = query_normalized->view(
        {batch_size, seq_len, num_attention_heads_, head_dim});
    auto key_heads = key_normalized->view({batch_size, seq_len, kv_heads, head_dim});
    auto value_heads = value_normalized->view({batch_size, seq_len, kv_heads, head_dim});

    if (spec_.proportional_rope) {
        query_heads = with_stage("q_rope_layout", [&] {
            return permute_for_proportional_rope(runtime, query_heads, head_dim,
                                                 spec_.rotary_dim);
        });
        key_heads = with_stage("k_rope_layout", [&] {
            return permute_for_proportional_rope(runtime, key_heads, head_dim,
                                                 spec_.rotary_dim);
        });
    }

    auto rope_positions = positions;
    if (rope_positions->ndim() == 2) {
        if (rope_positions->size(0) != batch_size) {
            throw std::invalid_argument(
                "Gemma4UnifiedAttention position ids batch mismatch");
        }
        rope_positions = rope_positions->contiguous(runtime);
    } else if (rope_positions->ndim() == 1) {
        if (batch_size != 1) {
            throw std::invalid_argument(
                "Gemma4UnifiedAttention 1-D position ids require batch size 1");
        }
        rope_positions = rope_positions->contiguous(runtime)->view({1, seq_len});
    } else {
        throw std::invalid_argument(
            "Gemma4UnifiedAttention position ids shape is unsupported");
    }

    query_heads = with_stage("rope_q", [&] {
        return rotary_emb_->forward(runtime, query_heads, rope_positions, true);
    });
    key_heads = with_stage("rope_k", [&] {
        return rotary_emb_->forward(runtime, key_heads, rope_positions, true);
    });

    const auto &visual_ranges = forward_context.mm_metadata.visual_token_ranges;
    const bool has_visual_ranges = visual_ranges.has_value() && !visual_ranges->empty();
    if (seq_len > 1 && has_visual_ranges) {
        // The vision-block bidirectional overlay cannot be expressed through
        // FlashAttention's causal/sliding-window interface, so image prefill
        // uses the model-local masked attention path instead.
        auto attention_output = with_stage("image_prefill_attention", [&] {
            return image_prefill_attention(runtime, query_heads, key_heads,
                                           value_heads, forward_context);
        });
        return with_stage("o_proj", [&] {
            return o_proj_->forward(runtime, attention_output);
        });
    }

    auto attention_output = with_stage("attention", [&] {
        return attention_->forward(query_heads, key_heads, value_heads,
                                   forward_context);
    });
    return with_stage("o_proj", [&] {
        return o_proj_->forward(runtime, attention_output);
    });
}

Tensor Gemma4UnifiedAttention::image_prefill_attention(
    Runtime &runtime,
    const Tensor &query,
    const Tensor &key,
    const Tensor &value,
    infinilm::global_state::ForwardContext &forward_context) const {
    const size_t batch_size = query->size(0);
    const size_t seq_len = query->size(1);
    const size_t num_heads = query->size(2);
    const size_t head_dim = query->size(3);
    const size_t kv_heads = key->size(2);
    const size_t value_dim = value->size(3);
    if (batch_size != 1 || num_heads % kv_heads != 0) {
        throw std::invalid_argument(
            "Gemma4 image prefill requires batch 1 and divisible GQA heads");
    }
    const auto &metadata = forward_context.attn_metadata;
    if (metadata.static_prefill_host.has_value()
        && metadata.static_prefill_host->past != 0) {
        throw std::invalid_argument(
            "Gemma4 image prefill does not support cached prefixes");
    }
    if (metadata.first_past_sequence_length.has_value()
        && *metadata.first_past_sequence_length != 0) {
        throw std::invalid_argument(
            "Gemma4 image prefill does not support cached prefixes");
    }
    if (query->dtype() != infinilm::runtime::DataType::kBFloat16) {
        throw std::invalid_argument(
            "Gemma4 image prefill currently requires bfloat16 attention");
    }
    const auto &ranges = forward_context.mm_metadata.visual_token_ranges;
    if (ranges.has_value() && ranges->size() % 2 != 0) {
        throw std::invalid_argument(
            "Gemma4 image prefill requires paired visual token ranges");
    }
    const bool apply_block_mask = ranges.has_value() && !ranges->empty();
    if (forward_context.kv_cache_vec.size() <= layer_idx_) {
        throw std::invalid_argument(
            "Gemma4 image prefill requires a layer KV cache");
    }

    auto k_permuted = key->permute({0, 2, 1, 3})->contiguous(runtime);
    auto v_permuted = value->permute({0, 2, 1, 3})->contiguous(runtime);
    auto kv_cache = forward_context.kv_cache_vec.at(layer_idx_);
    if (kv_cache->ndim() != 5 || kv_cache->size(1) != batch_size
        || kv_cache->size(2) != kv_heads || kv_cache->size(3) < seq_len) {
        throw std::invalid_argument(
            "Gemma4 image prefill KV cache shape is incompatible");
    }
    auto k_cache = kv_cache->narrow({{0, 0, 1}})->squeeze(0);
    auto v_cache = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    v_cache = v_cache->narrow({{3, 0, value_dim}});
    auto k_slice = k_cache->narrow({{2, 0, seq_len}});
    auto v_slice = v_cache->narrow({{2, 0, seq_len}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Copy::DefaultConfig(runtime.device().type()), k_permuted,
        false, k_slice);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Copy::DefaultConfig(runtime.device().type()), v_permuted,
        false, v_slice);

    const size_t group_size = num_heads / kv_heads;
    auto q_reshaped = query->permute({0, 2, 1, 3})->contiguous(runtime);
    auto q = q_reshaped->view(
        {batch_size * kv_heads, group_size * seq_len, head_dim});
    auto k = k_permuted->view({batch_size * kv_heads, seq_len, head_dim});
    auto v = v_permuted->view({batch_size * kv_heads, seq_len, value_dim});
    auto k_transposed = k->permute({0, 2, 1});

    auto attention_shape = q->shape();
    attention_shape.back() = seq_len;
    auto attention = Tensor::empty(runtime, attention_shape, query->dtype());
    const auto gemm_config = infini::ops::Gemm::DefaultConfig(runtime.device().type());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, q, k_transposed, std::optional<Tensor>{},
        std::optional<float>{1.0F}, std::optional<float>{0.0F},
        std::optional<int>{}, std::optional<int>{}, attention);

    constexpr uint16_t kMaskedBf16 = 0xFF80; // -inf
    std::vector<uint16_t> host_mask(seq_len * seq_len, kMaskedBf16);
    for (size_t q = 0; q < seq_len; ++q) {
        size_t lower = 0;
        if (spec_.window_left >= 0
            && q > static_cast<size_t>(spec_.window_left)) {
            lower = q - static_cast<size_t>(spec_.window_left);
        }
        for (size_t kv = lower; kv <= q; ++kv) {
            host_mask[q * seq_len + kv] = 0;
        }
    }
    if (apply_block_mask) {
        for (size_t index = 0; index < ranges->size(); index += 2) {
            const size_t start = ranges->at(index);
            const size_t end = ranges->at(index + 1);
            if (end < start || end > seq_len) {
                throw std::invalid_argument(
                    "Gemma4 visual token range is outside the prefill sequence");
            }
            for (size_t q = start; q < end; ++q) {
                for (size_t kv = start; kv < end; ++kv) {
                    host_mask[q * seq_len + kv] = 0;
                }
            }
        }
    }
    auto bias = Tensor::empty(runtime, {seq_len, seq_len}, query->dtype());
    runtime.memcpyH2D(bias->data(), host_mask.data(), bias->nbytes(), false);
    runtime.syncStream();

    auto attention_softmax = attention->view(
        {batch_size * num_heads, seq_len, seq_len});
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(runtime.device().type()),
        attention_softmax, bias, attention_softmax);
    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Softmax::DefaultConfig(runtime.device().type()),
        attention_softmax, int64_t{-1}, std::optional<infini::ops::DataType>{},
        attention_softmax);

    auto output_shape = attention->shape();
    output_shape.back() = value_dim;
    auto output = Tensor::empty(runtime, output_shape, query->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        gemm_config, attention, v, std::optional<Tensor>{},
        std::optional<float>{1.0F}, std::optional<float>{0.0F},
        std::optional<int>{}, std::optional<int>{}, output);

    return output->view({batch_size, num_heads, seq_len, value_dim})
        ->permute({0, 2, 1, 3})
        ->contiguous(runtime)
        ->view({batch_size, seq_len, num_heads * value_dim});
}

} // namespace infinilm::models::gemma4_unified
