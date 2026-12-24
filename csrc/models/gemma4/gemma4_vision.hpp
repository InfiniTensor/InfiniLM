#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "gemma4_config.hpp"
#include "gemma4_mm_ops.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4 {

class Gemma4ClippableLinear : public infinilm::weights::ModelWeights {
public:
    Gemma4ClippableLinear(infinilm::runtime::Runtime &runtime,
                          size_t in_features,
                          size_t out_features,
                          const infinilm::runtime::DataType &dtype,
                          bool use_clipped_linears);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &input) const;
    infinilm::runtime::Tensor forward_preclamped(infinilm::runtime::Runtime &runtime,
                                                 const infinilm::runtime::Tensor &preclamped_input) const;
    bool has_same_input_bounds(const Gemma4ClippableLinear &other) const;
    infinilm::runtime::Tensor clamp_input(infinilm::runtime::Runtime &runtime,
                                          const infinilm::runtime::Tensor &input) const;
    infinilm::runtime::Tensor clamp_output(infinilm::runtime::Runtime &runtime,
                                           const infinilm::runtime::Tensor &output) const;
    bool has_output_bounds() const;
    infinilm::runtime::Tensor weight() const { return linear_ ? linear_->weight() : infinilm::runtime::Tensor{}; }
    void release_linear() {
        child_weights_.erase("linear");
        linear_.reset();
    }

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

private:
    bool use_clipped_linears_;
    bool bounds_ready_{false};
    double input_min_{-INFINITY};
    double input_max_{INFINITY};
    double output_min_{-INFINITY};
    double output_max_{INFINITY};
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> linear_;
    infinilm::runtime::Tensor input_min_w_;
    infinilm::runtime::Tensor input_max_w_;
    infinilm::runtime::Tensor output_min_w_;
    infinilm::runtime::Tensor output_max_w_;
};

class Gemma4Embedder : public infinilm::weights::ModelWeights {
public:
    Gemma4Embedder(infinilm::runtime::Runtime &runtime,
                   size_t multimodal_hidden_size,
                   size_t text_hidden_size,
                   double rms_norm_eps,
                   const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &inputs) const;

private:
    size_t multimodal_hidden_size_;
    double rms_norm_eps_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    infinilm::runtime::Tensor norm_weight_;
};

class Gemma4VisionPatchEmbedder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionPatchEmbedder(infinilm::runtime::Runtime &runtime,
                              const Gemma4VisionSpec &spec,
                              const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixels,
                                      const std::vector<int64_t> &positions) const;

    infinilm::runtime::Tensor compute_pos_emb(infinilm::runtime::Runtime &runtime,
                                              const std::vector<int64_t> &positions) const;

    infinilm::runtime::Tensor forward_with_pos_emb(infinilm::runtime::Runtime &runtime,
                                                   const infinilm::runtime::Tensor &pixels,
                                                   const infinilm::runtime::Tensor &pos_emb) const;

private:
    size_t hidden_size_;
    size_t position_embedding_size_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_proj_;
    infinilm::runtime::Tensor position_embedding_table_;
};

class Gemma4VisionAttention : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionAttention(infinilm::runtime::Runtime &runtime,
                          const Gemma4VisionSpec &spec,
                          const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &cs_x,
                                      const infinilm::runtime::Tensor &cs_y,
                                      const infinilm::runtime::Tensor &rope_pos,
                                      const infinilm::runtime::Tensor &cu_seqlens) const;

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

private:
    size_t num_heads_;
    size_t head_dim_;
    double rms_norm_eps_;
    std::shared_ptr<Gemma4ClippableLinear> q_proj_;
    std::shared_ptr<Gemma4ClippableLinear> k_proj_;
    std::shared_ptr<Gemma4ClippableLinear> v_proj_;
    std::shared_ptr<Gemma4ClippableLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;
    infinilm::runtime::Tensor v_norm_weight_;
    infinilm::runtime::Tensor qkv_weight_;
};

class Gemma4VisionMLP : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionMLP(infinilm::runtime::Runtime &runtime,
                    const Gemma4VisionSpec &spec,
                    const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states) const;

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

private:
    std::shared_ptr<Gemma4ClippableLinear> gate_proj_;
    std::shared_ptr<Gemma4ClippableLinear> up_proj_;
    std::shared_ptr<Gemma4ClippableLinear> down_proj_;
    infinilm::runtime::Tensor gate_up_weight_;
};

class Gemma4VisionEncoderLayer : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoderLayer(infinilm::runtime::Runtime &runtime,
                             const Gemma4VisionSpec &spec,
                             const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &cs_x,
                                      const infinilm::runtime::Tensor &cs_y,
                                      const infinilm::runtime::Tensor &rope_pos,
                                      const infinilm::runtime::Tensor &cu_seqlens) const;

    // Fused inter-layer path: when prev_residual is set, performs
    // residual += h; h = input_layernorm(residual) via FusedAddRmsNorm, and
    // returns post-FFN norm output without the trailing residual Add.
    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward_fused(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_states,
        const infinilm::runtime::Tensor &prev_residual,
        const infinilm::runtime::Tensor &cs_x,
        const infinilm::runtime::Tensor &cs_y,
        const infinilm::runtime::Tensor &rope_pos,
        const infinilm::runtime::Tensor &cu_seqlens) const;

private:
    std::shared_ptr<infinilm::layers::RMSNorm> input_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_attention_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> pre_feedforward_layernorm_;
    std::shared_ptr<infinilm::layers::RMSNorm> post_feedforward_layernorm_;
    std::shared_ptr<Gemma4VisionAttention> self_attn_;
    std::shared_ptr<Gemma4VisionMLP> mlp_;
};

class Gemma4VisionEncoder : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionEncoder(infinilm::runtime::Runtime &runtime,
                        const Gemma4VisionSpec &spec,
                        const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &hidden_states,
                                      const infinilm::runtime::Tensor &cs_x,
                                      const infinilm::runtime::Tensor &cs_y,
                                      const infinilm::runtime::Tensor &rope_pos,
                                      const infinilm::runtime::Tensor &cu_seqlens) const;

private:
    std::vector<std::shared_ptr<Gemma4VisionEncoderLayer>> layers_;
};

class Gemma4VisionTower : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionTower(infinilm::runtime::Runtime &runtime,
                      const Gemma4VisionSpec &spec,
                      const infinilm::runtime::DataType &dtype);

    // pixels: [valid_patches, 3*patch*patch] bf16, positions: [valid_patches, 2] int64
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixels,
                                      const infinilm::runtime::Tensor &positions) const;

private:
    Gemma4VisionSpec spec_;
    std::shared_ptr<Gemma4VisionPatchEmbedder> patch_embedder_;
    std::shared_ptr<Gemma4VisionEncoder> encoder_;
    infinilm::runtime::Tensor std_bias_;
    infinilm::runtime::Tensor std_scale_;
    mutable std::vector<int64_t> cached_pos_host_;
    mutable infinilm::runtime::DataType cached_dtype_{infinilm::runtime::DataType::kBFloat16};
    mutable infinilm::runtime::Tensor cached_cs_x_;
    mutable infinilm::runtime::Tensor cached_cs_y_;
    mutable infinilm::runtime::Tensor cached_rope_pos_;
    mutable infinilm::runtime::Tensor cached_cu_seqlens_;
    mutable infinilm::runtime::Tensor cached_pos_emb_;
    mutable infinilm::runtime::Tensor cached_gather_idx_;
    mutable size_t cached_out_tokens_{0};
};

} // namespace infinilm::models::gemma4
