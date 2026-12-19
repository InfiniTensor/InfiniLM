#include "gemma4_unified_attention.hpp"
#include "../../execution/submit.hpp"
#include "../../global_state/global_state.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_unified_linear.hpp"
#include "runtime/runtime.hpp"

#include <exception>
#include <stdexcept>
#include <vector>

namespace infinilm::models::gemma4_unified {

using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

Gemma4UnifiedAttention::Gemma4UnifiedAttention(
    Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank_info,
    backends::AttentionBackend attention_backend,
    const LayerGeometry &geometry)
    : attention_backend_(attention_backend), layer_idx_(layer_idx), k_eq_v_(geometry.k_eq_v) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    runtime.assertOwnerThread();
    if (rank_info.tp_size != 1) {
        throw std::invalid_argument("Gemma4Unified attention currently requires TP size 1");
    }
    if (geometry.head_dim < 2 || geometry.rotary_dim == 0 || geometry.rotary_dim > geometry.head_dim
        || geometry.rotary_dim % 2 != 0 || geometry.num_key_value_heads == 0) {
        throw std::invalid_argument("Invalid Gemma4Unified per-layer attention geometry");
    }
    hidden_size_ = model_config->get<size_t>("hidden_size");
    num_heads_ = model_config->get<size_t>("num_attention_heads");
    num_kv_heads_ = geometry.num_key_value_heads;
    head_dim_ = geometry.head_dim;
    if (num_heads_ % num_kv_heads_ != 0) {
        throw std::invalid_argument("Gemma4Unified GQA heads must be divisible by KV heads");
    }

    try {
        const auto dtype = model_config->get_dtype();
        const double eps = model_config->get<double>("rms_norm_eps");
        const size_t max_positions = model_config->get<size_t>("max_position_embeddings");
        const bool bias = model_config->get<bool>("attention_bias");

        q_proj_ = this->bind_child("q_proj", make_gemma4_linear(
                                                 runtime, hidden_size_, num_heads_ * head_dim_, bias, dtype));
        k_proj_ = this->bind_child("k_proj", make_gemma4_linear(
                                                 runtime, hidden_size_, num_kv_heads_ * head_dim_, bias, dtype));
        if (!k_eq_v_) {
            v_proj_ = this->bind_child("v_proj", make_gemma4_linear(
                                                     runtime, hidden_size_, num_kv_heads_ * head_dim_, bias, dtype));
        }
        o_proj_ = this->bind_child("o_proj", make_gemma4_linear(
                                                 runtime, num_heads_ * head_dim_, hidden_size_, bias, dtype));

        q_norm_ = this->bind_child("q_norm", std::make_shared<Gemma4RMSNorm>(
                                                 runtime, head_dim_, eps, dtype, true));
        k_norm_ = this->bind_child("k_norm", std::make_shared<Gemma4RMSNorm>(
                                                 runtime, head_dim_, eps, dtype, true));
        v_norm_ = this->bind_child("v_norm", std::make_shared<Gemma4RMSNorm>(
                                                 runtime, head_dim_, eps, dtype, false));

        // HF/vLLM neox RoPE always pairs dim i with i + head_dim/2, so the
        // rotation extent is the full head_dim. "Proportional" RoPE (full
        // layers) then zeroes the frequencies of all but the first
        // `partial_rotary_factor * head_dim / 2` pairs. Sliding layers rotate
        // every pair (geometry.rotary_dim == head_dim).
        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(
            runtime, model_config, head_dim_, head_dim_, max_positions,
            geometry.rope_theta, infinilm::layers::RoPE::Algo::GPT_NEOX,
            dtype, runtime.device(), nullptr, std::nullopt, false,
            geometry.rotary_dim / 2);

        const std::vector<int64_t> window = geometry.sliding
                                              ? std::vector<int64_t>{geometry.window_left, 0}
                                              : std::vector<int64_t>{-1, -1};
        // The unfused CUDA prefill matches more BF16 greedy reference outputs.
        // Decode still uses the static cache backend's device fast path.
        const auto device_type = runtime.device().type();
        const bool is_nvidia = device_type == infinilm::runtime::Device::Type::kNvidia;
        const bool is_ascend = device_type == infinilm::runtime::Device::Type::kAscend;
        const bool fuse_prefill = model_config->get_or<bool>(
            "fuse_static_prefill", !is_nvidia && !is_ascend);
        // All backends use the reference SDPA path so the Tensor/Additive
        // mask semantics match HF; on Ascend the Torch SDPA provider converts
        // the mask to boolean and dispatches to aclnnFlashAttentionScore.
        const bool use_reference_sdpa = true;
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_heads_, head_dim_, 1.0f, num_kv_heads_, layer_idx_,
            infinilm::runtime::Tensor(), infinilm::runtime::Tensor(),
            attention_backend_, infinilm::quantization::KVQuantAlgo::NONE, window, fuse_prefill,
            use_reference_sdpa);

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) {
            std::terminate();
        }
        throw;
    }
}

Tensor Gemma4UnifiedAttention::forward(const Tensor &positions,
                                       const Tensor &hidden_states,
                                       infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    const bool paged = attention_backend_ == backends::AttentionBackend::PAGED_ATTN;

    auto projected_input = hidden_states;
    auto q = q_proj_->forward(runtime, projected_input);
    auto k = k_proj_->forward(runtime, projected_input);

    auto position_ids = positions;
    Tensor q_view, k_view, v_view, raw_k_view;
    size_t token_count = 0, batch_size = 1, seq_len = 0;
    if (!paged) {
        const auto shape = hidden_states->shape();
        if (shape.size() != 3) {
            throw std::invalid_argument("Gemma4Unified static attention expects [batch, seq, hidden]");
        }
        batch_size = shape[0];
        seq_len = shape[1];
        token_count = batch_size * seq_len;
        q_view = q->view({token_count, num_heads_, head_dim_});
        raw_k_view = k->view({token_count, num_kv_heads_, head_dim_});
        k_view = raw_k_view;
        const auto pos_shape = positions->shape();
        if (pos_shape.size() == 2 && pos_shape[0] == shape[0]) {
            position_ids = positions->contiguous(runtime);
        } else if (pos_shape.size() == 1 && shape[0] == 1) {
            position_ids = positions->contiguous(runtime)->view({1, pos_shape[0]});
        } else {
            throw std::invalid_argument("Gemma4Unified unexpected position_ids shape");
        }
    } else {
        const auto shape = hidden_states->shape();
        if (shape.size() == 3 && shape[0] == 1) {
            token_count = shape[1];
        } else if (shape.size() == 2) {
            token_count = shape[0];
        } else {
            throw std::invalid_argument("Gemma4Unified paged attention expects [seq, hidden] or [1, seq, hidden]");
        }
        seq_len = token_count;
        q_view = q->view({token_count, num_heads_, head_dim_});
        raw_k_view = k->view({token_count, num_kv_heads_, head_dim_});
        k_view = raw_k_view;
        const auto pos_shape = positions->shape();
        if (pos_shape.size() == 2) {
            position_ids = positions->narrow({{0, 0, 1}})->view({pos_shape[1]});
        } else if (pos_shape.size() != 1) {
            throw std::invalid_argument("Gemma4Unified unexpected paged position_ids shape");
        }
        position_ids = position_ids->contiguous(runtime);
    }

    q_view = q_norm_->forward(runtime, q_view);
    k_view = k_norm_->forward(runtime, k_view);
    if (k_eq_v_) {
        // HF: `value_states = key_states` before k_norm, then V-norm (no scale).
        v_view = v_norm_->forward(runtime, raw_k_view);
    } else {
        auto v = v_proj_->forward(runtime, projected_input);
        v_view = v_norm_->forward(runtime, v->view({token_count, num_kv_heads_, head_dim_}));
    }

    // Static attention consumes 4D [batch, seq, head, dim] tensors; the paged
    // backend consumes 3D [seq, head, dim].  RoPE is applied on the final
    // layout (in place), matching the generic attention-layer contract.
    Tensor q_attn = q_view, k_attn = k_view, v_attn = v_view;
    if (!paged) {
        q_attn = q_view->view({batch_size, seq_len, num_heads_, head_dim_});
        k_attn = k_view->view({batch_size, seq_len, num_kv_heads_, head_dim_});
        v_attn = v_view->view({batch_size, seq_len, num_kv_heads_, head_dim_});
    }

    // HF rounds each product to the model dtype before the final addition.
    // Slot 2 is the native staged-rounding implementation on CUDA, Mars, and
    // MetaX (slot 1 is reserved for the Torch reference implementation).
    const auto type = runtime.device().type();
    const std::optional<size_t> rope_impl = type == infinilm::runtime::Device::Type::kMars
                                                 || type == infinilm::runtime::Device::Type::kMetax
                                                 || type == infinilm::runtime::Device::Type::kNvidia
                                              ? std::optional<size_t>{2}
                                              : std::nullopt;
    rotary_emb_->forward(runtime, q_attn, k_attn, q_attn, k_attn, position_ids, rope_impl);

    auto attn_output = attn_->forward(q_attn, k_attn, v_attn, forward_context);
    return o_proj_->forward(runtime, attn_output);
}

} // namespace infinilm::models::gemma4_unified
