#pragma once

#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../runtime/runtime.hpp"
#include "../../weights/weights.hpp"
#include <base/fill.h>
#include <base/moe_align_block_size.h>
#include <base/moe_fused_dense_gelu.h>
#include <base/topk_softmax.h>
#include <memory>
#include <optional>
#include <utility>

namespace infinilm::models::gemma4 {

class Gemma4Router : public infinilm::weights::ModelWeights {
public:
    Gemma4Router(infinilm::runtime::Runtime &runtime,
                 size_t hidden_size,
                 size_t num_experts,
                 size_t top_k_experts,
                 double rms_norm_eps,
                 const infinilm::runtime::DataType &dtype);

    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_flat) const;

    std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> forward_prenormed(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &normed_flat) const;

    void process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool pre_transpose) override;

    infinilm::runtime::Tensor per_expert_scale() const { return per_expert_scale_; }
    infinilm::runtime::Tensor norm_weight() const { return norm_weight_; }
    size_t num_experts() const { return num_experts_; }

private:
    bool router_scaled_{false};
    mutable size_t workspace_tokens_{0};
    mutable infinilm::runtime::Tensor scores_workspace_;
    mutable infinilm::runtime::Tensor indices_workspace_;
    mutable infinilm::runtime::Tensor scratch_workspace_;
    mutable infinilm::runtime::Tensor logits_workspace_;
    size_t hidden_size_;
    size_t num_experts_;
    size_t top_k_experts_;
    double rms_norm_eps_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> proj_;
    infinilm::runtime::Tensor scale_;
    infinilm::runtime::Tensor per_expert_scale_;
    infinilm::runtime::Tensor norm_weight_;
};

class Gemma4Experts : public infinilm::weights::ModelWeights {
public:
    Gemma4Experts(infinilm::runtime::Runtime &runtime,
                  size_t hidden_size,
                  size_t intermediate_size,
                  size_t num_experts,
                  const infinilm::runtime::DataType &dtype);

    infinilm::runtime::Tensor forward(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &hidden_flat,
        const infinilm::runtime::Tensor &topk_weights,
        const infinilm::runtime::Tensor &topk_ids) const;

    infinilm::runtime::Tensor gate_up_proj() const { return gate_up_proj_; }
    infinilm::runtime::Tensor down_proj() const { return down_proj_; }

private:
    size_t hidden_size_;
    size_t intermediate_size_;
    size_t num_experts_;
    size_t block_size_{16};
    infinilm::runtime::Tensor gate_up_proj_;
    infinilm::runtime::Tensor down_proj_;
    mutable infinilm::runtime::Tensor sorted_token_ids_;
    mutable infinilm::runtime::Tensor expert_ids_;
    mutable infinilm::runtime::Tensor num_tokens_post_padded_;
    mutable size_t sorted_token_ids_capacity_{0};
    mutable size_t expert_ids_capacity_{0};
    mutable infinilm::runtime::Tensor output_workspace_;
    mutable size_t output_tokens_capacity_{0};
};

} // namespace infinilm::models::gemma4
