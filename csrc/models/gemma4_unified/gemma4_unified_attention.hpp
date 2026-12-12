#pragma once

#include <memory>
#include <vector>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class RMSNorm;
class RoPE;
} // namespace infinilm::layers
namespace infinilm::layers::attention {
class AttentionLayer;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class ProportionalRoPE;

/**
 * @brief gemma4 custom Attention (S4: STATIC prefill with a custom additive
 *        mask).
 *
 * Two layer types are resolved from layer_types[layer_idx] (config-driven;
 * tiny and 12B share one code path):
 *   sliding_attention layers: head_dim=config.head_dim, KV heads=
 *                             num_key_value_heads, q/k/v fused into a single
 *                             GEMM (QKVParallelLinear, P1-A; the training
 *                             weights are still registered under the original
 *                             checkpoint keys q_proj/k_proj/v_proj, so the
 *                             weight keys are unchanged); RoPE=standard
 *                             (theta=1e4, full width, framework RoPE reused)
 *   full_attention layers:    head_dim=config.global_head_dim, KV heads=
 *                             num_global_key_value_heads, no v_proj
 *                             (attention_k_eq_v: v = v_norm(k_proj(x)) with a
 *                             weight-free v_norm); RoPE=proportional
 *                             (theta=1e6, table-driven, ProportionalRoPE)
 *
 * Numerics (aligned with HF, pinned point by point):
 *   scaling = 1.0 (not 1/sqrt(d)); q/k norms are learnable (RMSNorm); softmax
 *   is done inside the attention implementation with fp32 accumulation (the
 *   same op chain as the framework STATIC generic path).
 *
 * S4 changes (R8 closed + vision bidirectional mask, design doc DR-3):
 *   Prefill with seq_len > 1 takes the in-model implementation
 *   (`forward_static_prefill_`):
 *     - Isomorphic op by op to the framework StaticAttentionImpl generic path
 *       (GEMM -> additive mask -> Softmax -> GEMM; future visibility is fully
 *       decided by the additive -inf mask - the framework's Tril(scores)
 *       pre-zeroing has been removed, see .cpp for the regression guard);
 *       text numerics are identical to S3 (same op sequence on the scoring
 *       corpus);
 *     - The additive mask is built on device: causal (Fill+Triu) union left
 *       sliding window (Fill+Tril, true sliding window, R8) union vision
 *       blocks bidirectional (the block sub-mask is zeroed per
 *       forward_context.mm_metadata.visual_token_ranges via an on-device
 *       Copy; nothing goes through the CPU, satisfying the ban on
 *       operator-level CPU fallback);
 *     - The KV cache update (including per-layer heterogeneous geometry) is
 *       done inside the model, the same way as the framework
 *       do_kv_cache_update.
 *   Decode with seq_len == 1 takes the in-model custom path (P1-D,
 *   `forward_static_decode_`):
 *     - Isomorphic op by op to the framework StaticAttentionImpl generic
 *       decode (GEMM -> Softmax -> GEMM); for total <= window it is
 *       bit-identical to the old (framework) path;
 *     - Sliding layers truncate the KV read to the most recent
 *       sliding_window tokens per HF semantics (visible set =
 *       [max(0, total-W), total), matching the prefill Tril(d=past-W) mask
 *       formula), fixing ledger item L1 (the old decode did not truncate the
 *       window and read extra KV when total > W);
 *     - If preconditions (batch=1, static cache capacity 1, complete metadata
 *       snapshot, ...) are not met, it falls back to the framework
 *       AttentionLayer (behavior exactly as before P1-D).
 *
 * Limits (explicit failure instead of silent mismatch): STATIC backend only,
 * single-request (batch=1) prefill, KV cache dtype equal to the model dtype,
 * vision-block prefill requires past==0 (one-shot prompt prefill), and no
 * graph recording (isGraphRecording).
 */
class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    size_t layer_idx,
                    const engine::distributed::RankInfo &rank,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config,
                    std::shared_ptr<infinilm::layers::RoPE> sliding_rope,
                    std::shared_ptr<ProportionalRoPE> global_rope);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    // P1-A: the fused QKV projection adds no checkpoint prefix (the split
    // weights q_proj/k_proj/v_proj are registered directly on this node via
    // register_fn), but it must participate in the
    // process_weights_after_loading traversal (to rebuild the split views
    // after pre_transpose/quantization reordering). The mechanism matches the
    // loading_children override in the mainline qwen3_attention.hpp.
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = infinilm::weights::ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        return result;
    }

    bool is_sliding() const { return is_sliding_; }
    size_t layer_idx() const { return layer_idx_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_attention_heads() const { return num_attention_heads_; }
    size_t num_key_value_heads() const { return num_key_value_heads_; }

protected:
    // S4: custom prefill for the STATIC backend (causal + true sliding
    // window + vision block bidirectional mask, built on device).
    // q/k/v inputs are [1, seq, heads, head_dim] tensors after RoPE, not yet
    // passed through AttentionLayer.
    infinilm::runtime::Tensor forward_static_prefill_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_4d,
        const infinilm::runtime::Tensor &k_4d,
        const infinilm::runtime::Tensor &v_4d,
        infinilm::global_state::ForwardContext &forward_context) const;

    // P1-D: custom decode for the STATIC backend (window truncation on
    // sliding layers; q/k/v are [1, 1, heads, head_dim] tensors after RoPE).
    // Falls back to the framework AttentionLayer when preconditions fail.
    infinilm::runtime::Tensor forward_static_decode_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_4d,
        const infinilm::runtime::Tensor &k_4d,
        const infinilm::runtime::Tensor &v_4d,
        infinilm::global_state::ForwardContext &forward_context) const;

    // B2 (pre-registered 2026-12-10): fused decode fast path - three RMSNorms
    // on q/k/v + q/k RoPE + KV cache writes are merged into the single
    // InfiniOps op gemma_qkv_post. Preconditions are the same as
    // forward_static_decode_; if any is unmet, an empty Tensor is returned
    // (the caller falls back to the per-op path).
    infinilm::runtime::Tensor forward_static_decode_fused_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q,
        const infinilm::runtime::Tensor &k,
        const infinilm::runtime::Tensor &v,
        const infinilm::runtime::Tensor &positions,
        infinilm::global_state::ForwardContext &forward_context) const;

    // Global layers: separate q/k projections (no v_proj,
    // attention_k_eq_v).
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> k_proj_;
    // Sliding layers: q/k/v fused into a single GEMM (P1-A). Weights are
    // registered under the three key groups q_proj.weight / k_proj.weight /
    // v_proj.weight; this object itself occupies no checkpoint prefix and
    // participates in post-load processing through loading_children().
    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;

    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope_;
    std::shared_ptr<ProportionalRoPE> global_rope_;
    // All-ones weight of the all-layer weight-free v_norm (not part of
    // state_dict).
    infinilm::runtime::Tensor v_norm_ones_;

    size_t layer_idx_{0};
    size_t head_dim_{0};
    size_t num_attention_heads_{0};
    size_t num_key_value_heads_{0};
    size_t sliding_window_{0};
    double rms_norm_eps_{0.0};
    bool is_sliding_{false};
    ::infinilm::backends::AttentionBackend attention_backend_;
};

} // namespace infinilm::models::gemma4_unified
