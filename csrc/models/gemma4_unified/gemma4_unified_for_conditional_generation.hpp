#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../models_registry.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedModel;

/**
 * @brief gemma4_unified (composite multimodal, encoder-free) top-level model -
 *        text numerics brought up in S3.
 *
 * Implemented:
 *  - Weight tree (S2): model.language_model.* / model.vision_embedder.* /
 *    model.embed_vision.embedding_projection /
 *    model.embed_audio.embedding_projection / lm_head (tied, filled by the
 *    python loader's tie special case; see the operation card);
 *  - forward: model forward (text) -> packed-prefill last-token gather (same
 *    as TextCausalLM) -> lm_head -> final softcap (cap*tanh(x/cap); tanh uses
 *    the profile-provided Tanh op when present, else the disclosed sigmoid
 *    fallback 2*sigmoid(2x)-1);
 *  - reset_cache: per-layer heterogeneous KV allocation (sliding layers
 *    head_dim/KV heads vs global layers global_head_dim/1 head; STATIC
 *    backend only).
 *
 * Status: the S4 vision path (device-side bidirectional-mask prefill + true
 * sliding window) and the S5 audio path are implemented and accepted (tiny +
 * 12B); S6: tests + PR.
 */
class Gemma4UnifiedForConditionalGeneration : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

    // The rank worker prepares the STATIC static_prefill_host/decode metadata
    // only when the model promises that the request state lives solely in the
    // ordinary KV cache (rank_worker.cpp); gemma4_unified's only request state
    // is the KV cache (vision features are inputs), so this returns true
    // (precedent: the TextCausalLM template text_causal_lm.hpp overrides the
    // same virtual; note: the qwen3_vl top level does not override it, as
    // recorded in the S3 operation card).
    bool supports_kv_only_prepare() const override { return true; }

protected:
    std::shared_ptr<Gemma4UnifiedModel> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    double softcap_{0.0};                        // final_logit_softcapping;
                                                 // absent/null disables it
                                                 // (HF None semantics); a
                                                 // present value must be > 0
    infinilm::runtime::Tensor last_token_shift_; // int32 [-1], used by the
                                                 // packed-prefill last-token
                                                 // gather
    // P1-C: the softcap constant tensors (1/cap and cap; plus 2 and -1 for
    // the sigmoid tanh fallback) are cached per shape (decode shapes are
    // fixed, so Fill runs once).
    mutable infinilm::runtime::Tensor softcap_scale_inv_;
    mutable infinilm::runtime::Tensor softcap_scale_;
    mutable infinilm::runtime::Tensor softcap_two_;
    mutable infinilm::runtime::Tensor softcap_minus_one_;
};

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
