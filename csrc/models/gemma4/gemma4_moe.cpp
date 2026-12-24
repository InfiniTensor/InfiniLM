#include "gemma4_moe.hpp"
#include "gemma4_ops.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../models/models_registry.hpp"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace infinilm::models::gemma4 {

Gemma4Router::Gemma4Router(infinilm::runtime::Runtime &runtime,
                           size_t hidden_size,
                           size_t num_experts,
                           size_t top_k_experts,
                           double rms_norm_eps,
                           const infinilm::runtime::DataType &dtype)
    : hidden_size_(hidden_size),
      num_experts_(num_experts),
      top_k_experts_(top_k_experts),
      rms_norm_eps_(rms_norm_eps) {
    runtime.assertOwnerThread();
    try {
        proj_ = std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
            runtime, hidden_size, num_experts, false, dtype);
        this->bind_child("proj", proj_);
        scale_ = this->bind_weight("scale", infinilm::weights::Weight(runtime, {hidden_size}, dtype));
        per_expert_scale_ = this->bind_weight(
            "per_expert_scale", infinilm::weights::Weight(runtime, {num_experts}, dtype));
        norm_weight_ = infinilm::runtime::Tensor::empty(runtime, {hidden_size}, dtype);
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            norm_weight_, 1.0, norm_weight_);
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

void Gemma4Router::process_weights_after_loading(
    infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    if (router_scaled_) {
        return;
    }
    // route = softmax(proj(rms_norm(x) * scale * hidden^-0.5)); fold the
    // constant scale into proj.weight so decode skips two elementwise kernels
    // per MoE layer.
    auto proj_weight = proj_->weight();
    auto scaled = gemma4_mul_tensor(runtime, proj_weight, scale_);
    scaled = gemma4_mul_scalar(runtime, scaled, 1.0 / std::sqrt(static_cast<double>(hidden_size_)));
    proj_weight->copy_from(runtime, scaled);
    if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
        runtime.syncStream();
    }
    router_scaled_ = true;
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> Gemma4Router::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_flat) const {
    if (hidden_flat->ndim() != 2 || hidden_flat->size(1) != hidden_size_) {
        throw std::invalid_argument("Gemma4 router expects [tokens, hidden] input");
    }
    auto normed = gemma4_rms_norm_raw(runtime, hidden_flat, norm_weight_, static_cast<float>(rms_norm_eps_));
    return forward_prenormed(runtime, normed);
}

std::pair<infinilm::runtime::Tensor, infinilm::runtime::Tensor> Gemma4Router::forward_prenormed(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &normed) const {
    if (normed->ndim() != 2 || normed->size(1) != hidden_size_) {
        throw std::invalid_argument("Gemma4 router expects [tokens, hidden] input");
    }
    const size_t tokens = normed->size(0);
    infinilm::runtime::Tensor logits;
    if (runtime.isGraphRecording()) {
        logits = infinilm::runtime::Tensor::empty(
            runtime, {tokens, num_experts_}, normed->dtype());
    } else {
        if (!logits_workspace_ || logits_workspace_->size(0) < tokens) {
            logits_workspace_ = infinilm::runtime::Tensor::empty(
                runtime, {tokens, num_experts_}, normed->dtype());
        }
        logits = logits_workspace_->size(0) == tokens
                   ? logits_workspace_
                   : logits_workspace_->narrow({{0, 0, tokens}});
    }
    infinilm::layers::linear::dense_projection(
        runtime, normed, proj_->weight(),
        std::optional<infinilm::runtime::Tensor>{}, 1.0f,
        std::optional<infinilm::runtime::DataType>{}, false, logits);
    infinilm::runtime::Tensor scores, indices, scratch;
    if (runtime.isGraphRecording()) {
        scores = infinilm::runtime::Tensor::empty(
            runtime, {tokens, top_k_experts_}, infinilm::runtime::DataType::kFloat32);
        indices = infinilm::runtime::Tensor::empty(
            runtime, {tokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);
        scratch = infinilm::runtime::Tensor::empty(
            runtime, {tokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);
    } else {
        if (workspace_tokens_ < tokens) {
            workspace_tokens_ = tokens;
            scores_workspace_ = infinilm::runtime::Tensor::empty(
                runtime, {tokens, top_k_experts_}, infinilm::runtime::DataType::kFloat32);
            indices_workspace_ = infinilm::runtime::Tensor::empty(
                runtime, {tokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);
            scratch_workspace_ = infinilm::runtime::Tensor::empty(
                runtime, {tokens, top_k_experts_}, infinilm::runtime::DataType::kInt32);
        }
        scores = workspace_tokens_ == tokens
                   ? scores_workspace_
                   : scores_workspace_->narrow({{0, 0, tokens}});
        indices = workspace_tokens_ == tokens
                    ? indices_workspace_
                    : indices_workspace_->narrow({{0, 0, tokens}});
        scratch = workspace_tokens_ == tokens
                    ? scratch_workspace_
                    : scratch_workspace_->narrow({{0, 0, tokens}});
    }
    infini::ops::TopkSoftmaxConfig topk_config{0.0f, 0.0f};
    topk_config.set_implementation_index(
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    infinilm::execution::submit<infini::ops::TopkSoftmax>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, topk_config,
        logits, std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{}, true,
        scores, indices, scratch);
    return {scores, indices};
}

Gemma4Experts::Gemma4Experts(infinilm::runtime::Runtime &runtime,
                             size_t hidden_size,
                             size_t intermediate_size,
                             size_t num_experts,
                             const infinilm::runtime::DataType &dtype)
    : hidden_size_(hidden_size),
      intermediate_size_(intermediate_size),
      num_experts_(num_experts) {
    runtime.assertOwnerThread();
    try {
        gate_up_proj_ = this->bind_weight(
            "gate_up_proj",
            infinilm::weights::Weight(
                runtime, {num_experts, 2 * intermediate_size, hidden_size}, dtype));
        down_proj_ = this->bind_weight(
            "down_proj",
            infinilm::weights::Weight(
                runtime, {num_experts, hidden_size, intermediate_size}, dtype));
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4Experts::forward(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_flat,
    const infinilm::runtime::Tensor &topk_weights,
    const infinilm::runtime::Tensor &topk_ids) const {
    if (hidden_flat->ndim() != 2 || hidden_flat->size(1) != hidden_size_) {
        throw std::invalid_argument("Gemma4 experts expect [tokens, hidden] input");
    }
    if (topk_ids->ndim() != 2 || topk_ids->size(0) != hidden_flat->size(0)) {
        throw std::invalid_argument("Gemma4 experts topk_ids shape mismatch");
    }
    const size_t tokens = hidden_flat->size(0);
    const size_t topk = topk_ids->size(1);
    if (topk_weights->shape() != topk_ids->shape()) {
        throw std::invalid_argument("Gemma4 experts topk_weights shape mismatch");
    }
    const size_t pairs = tokens * topk;
    const size_t align_experts = num_experts_ + 1;
    const size_t max_padded = pairs < align_experts
                                ? pairs * block_size_
                                : pairs + align_experts * (block_size_ - 1);
    const size_t sorted_cap = ((max_padded + 3) / 4) * 4;
    const size_t blocks_cap = (max_padded + block_size_ - 1) / block_size_;
    infinilm::runtime::Tensor sorted_token_ids, expert_ids, num_tokens_post_padded, output;
    if (runtime.isGraphRecording()) {
        sorted_token_ids = infinilm::runtime::Tensor::empty(
            runtime, {sorted_cap}, infinilm::runtime::DataType::kInt32);
        expert_ids = infinilm::runtime::Tensor::empty(
            runtime, {blocks_cap}, infinilm::runtime::DataType::kInt32);
        num_tokens_post_padded = infinilm::runtime::Tensor::empty(
            runtime, {1}, infinilm::runtime::DataType::kInt32);
        output = infinilm::runtime::Tensor::empty(
            runtime, {tokens, hidden_size_}, hidden_flat->dtype());
    } else {
        if (!sorted_token_ids_ || sorted_token_ids_capacity_ < sorted_cap) {
            sorted_token_ids_ = infinilm::runtime::Tensor::empty(
                runtime, {sorted_cap}, infinilm::runtime::DataType::kInt32);
            sorted_token_ids_capacity_ = sorted_cap;
        }
        if (!expert_ids_ || expert_ids_capacity_ < blocks_cap) {
            expert_ids_ = infinilm::runtime::Tensor::empty(
                runtime, {blocks_cap}, infinilm::runtime::DataType::kInt32);
            expert_ids_capacity_ = blocks_cap;
        }
        if (!num_tokens_post_padded_) {
            num_tokens_post_padded_ = infinilm::runtime::Tensor::empty(
                runtime, {1}, infinilm::runtime::DataType::kInt32);
        }
        if (!output_workspace_ || output_tokens_capacity_ < tokens) {
            output_workspace_ = infinilm::runtime::Tensor::empty(
                runtime, {tokens, hidden_size_}, hidden_flat->dtype());
            output_tokens_capacity_ = tokens;
        }
        sorted_token_ids = sorted_token_ids_;
        expert_ids = expert_ids_;
        num_tokens_post_padded = num_tokens_post_padded_;
        output = output_tokens_capacity_ == tokens
                   ? output_workspace_
                   : output_workspace_->narrow({{0, 0, tokens}});
    }
    // The MoeFusedDenseGelu small-token fast path directly reads topk ids and
    // does not consume alignment metadata; skip its launch for decode batches.
    const bool decode_fast_path = tokens <= 16 && hidden_flat->dtype() == infinilm::runtime::DataType::kBFloat16 && topk_weights->dtype() == infinilm::runtime::DataType::kFloat32 && topk_ids->dtype() == infinilm::runtime::DataType::kInt32;
    if (!decode_fast_path) {
        infinilm::execution::submit<infini::ops::MoeAlignBlockSize>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            infini::ops::MoeAlignBlockSize::DefaultConfig(runtime.device().type()),
            topk_ids, std::optional<infinilm::runtime::Tensor>{},
            static_cast<int64_t>(num_experts_), static_cast<int64_t>(block_size_),
            sorted_token_ids, expert_ids, num_tokens_post_padded);
    }
    infinilm::execution::submit<infini::ops::MoeFusedDenseGelu>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::MoeFusedDenseGelu::DefaultConfig(runtime.device().type()),
        output, hidden_flat, gate_up_proj_, down_proj_, topk_weights, topk_ids,
        sorted_token_ids, expert_ids, num_tokens_post_padded, block_size_,
        std::optional<infinilm::runtime::Tensor>{},
        std::optional<infinilm::runtime::Tensor>{});
    return output;
}

} // namespace infinilm::models::gemma4
