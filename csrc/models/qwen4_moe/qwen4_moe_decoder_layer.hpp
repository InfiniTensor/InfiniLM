#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../weights/weights.hpp"
#include "../qwen3_5/qwen3_5_attention.hpp"
#include "../qwen3_next/qwen3_next_gated_deltanet.hpp"
#include "../qwen3_next/qwen3_next_sparse_moe_block.hpp"
#include "qwen4_moe_ple.hpp"
#include "runtime/runtime.hpp"
#include <array>
#include <memory>
#include <string>
#include <tuple>

namespace infinilm::models::qwen4_moe {

/// Qwen4 MoE decoder layer with hyper-connection residual streams.
/// The layer operates on [B,S,hc_count*H] hyper-connection states
/// and uses GatedResidual blocks to mix/inject per-sub-block outputs.
class Qwen4MoeDecoderLayer : public infinilm::weights::ModelWeights {
public:
    Qwen4MoeDecoderLayer(infinilm::runtime::Runtime &runtime,
                         std::shared_ptr<infinilm::config::ModelConfig> model_config,
                         size_t layer_idx,
                         const engine::distributed::RankInfo &rank_info,
                         backends::AttentionBackend attention_backend,
                         const layers::moe::EPConfig &ep_config);

    /// Forward pass on hyper-connection states.
    /// positions: standard position ids
    /// hyper_states: [B,S,hc_count*H] input
    /// prev_block_output/prev_injection: pending block from the previous layer
    /// Returns (hidden_states, block_output, injection_weights)
    std::tuple<infinilm::runtime::Tensor,
               infinilm::runtime::Tensor,
               infinilm::runtime::Tensor>
    forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &input_ids,
        infinilm::runtime::Tensor &hyper_states,
        const infinilm::runtime::Tensor &prev_block_output,
        const infinilm::runtime::Tensor &prev_injection,
        infinilm::global_state::ForwardContext &forward_context);

    /// GatedResidual combine: orig + block_out * inj_w -> [B,S,hc_count*H]
    infinilm::runtime::Tensor hc_combine(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hyper_input,
        const infinilm::runtime::Tensor &block_output,
        const infinilm::runtime::Tensor &injection_weights);

    void process_weights_after_loading(
        infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    size_t layer_idx() const { return layer_idx_; }
    bool has_full_attention() const { return self_attn_ != nullptr; }
    bool has_linear_attention() const { return linear_attn_ != nullptr; }
    std::shared_ptr<qwen3_5::Qwen35Attention> self_attn() { return self_attn_; }
    std::shared_ptr<qwen3_next::Qwen3NextGatedDeltaNet> linear_attn() { return linear_attn_; }
    std::shared_ptr<Qwen4MoePLELayer> ple() { return ple_; }

protected:
    /// GatedResidual mix: normed -> low-rank gate -> mixed input [B,S,H].
    /// When a pending block is passed, its combine shares the norm launch and
    /// the residual it produces is returned as the fourth element; otherwise
    /// the fourth element is `hyper_input` itself.
    /// Returns (mixed, normed_hyper, injection_weights, residual)
    std::tuple<infinilm::runtime::Tensor,
               infinilm::runtime::Tensor,
               infinilm::runtime::Tensor,
               infinilm::runtime::Tensor>
    hc_mix(infinilm::runtime::Runtime &runtime,
           const infinilm::runtime::Tensor &hyper_input,
           bool is_attn,
           const infinilm::runtime::Tensor &combine_block = infinilm::runtime::Tensor(),
           const infinilm::runtime::Tensor &combine_inject = infinilm::runtime::Tensor());

    /// Unfused hyper-connection mix, kept as the numerical reference.
    std::tuple<infinilm::runtime::Tensor,
               infinilm::runtime::Tensor,
               infinilm::runtime::Tensor>
    hc_mix_reference(infinilm::runtime::Runtime &runtime,
                     const infinilm::runtime::Tensor &hyper_input,
                     bool is_attn);

    infinilm::runtime::Tensor concat_norm_weights(
        infinilm::runtime::Runtime &runtime,
        const std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> &norms);

    static void fold_weight_scale(infinilm::runtime::Runtime &runtime,
                                  infinilm::runtime::Tensor weight,
                                  double scale);

    // Stacked [down; inject] weight; both projections read the same input.
    infinilm::runtime::Tensor concat_projection_weights(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &first,
        const infinilm::runtime::Tensor &second) const;

    size_t layer_idx_;
    std::string layer_type_;
    size_t hidden_size_;
    size_t hc_count_;
    size_t hc_hidden_size_;
    size_t hc_lowrank_;
    bool folded_scales_{false};
    double hc_norm_eps_{1e-6};
    infinilm::runtime::Tensor hc_norm_weight_attn_;
    infinilm::runtime::Tensor hc_norm_weight_mlp_;
    infinilm::runtime::Tensor hc_down_inject_attn_;
    infinilm::runtime::Tensor hc_down_inject_mlp_;

    // Per-layer hyper-connection weights
    std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> hc_norm_attn_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_mix_down_attn_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_mix_up_attn_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> block_inject_attn_;

    std::array<std::shared_ptr<infinilm::layers::RMSNorm>, 4> hc_norm_mlp_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_mix_down_mlp_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> input_mix_up_mlp_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> block_inject_mlp_;

    // Sub-blocks (reused from Qwen3.5/Next)
    std::shared_ptr<qwen3_5::Qwen35Attention> self_attn_;
    std::shared_ptr<qwen3_next::Qwen3NextGatedDeltaNet> linear_attn_;
    std::shared_ptr<qwen3_next::Qwen3NextSparseMoeBlock> mlp_;
    std::shared_ptr<Qwen4MoePLELayer> ple_;
};

} // namespace infinilm::models::qwen4_moe
