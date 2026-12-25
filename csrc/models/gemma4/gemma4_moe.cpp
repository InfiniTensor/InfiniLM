#include "gemma4_moe.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/linear/linear.hpp"
#include "engine/distributed/communication_group.hpp"
#include "runtime/runtime.hpp"

#include <base/cast.h>
#include <base/embedding.h>
#include <base/fill.h>
#include <base/moe_align_block_size.h>
#include <base/moe_fused_dense.h>
#include <base/mul.h>
#include <base/rms_norm.h>
#include <base/topk_softmax.h>

#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {
namespace {

using runtime::DataType;
using runtime::Device;
using runtime::Runtime;
using runtime::Shape;
using runtime::Tensor;

constexpr auto device_only = execution::RecordingPolicy::DeviceOnly;
constexpr size_t kAlignBlockSize = 16;

void require_accelerator(Runtime &runtime, DataType dtype) {
    runtime.assertOwnerThread();
    if (runtime.device().type() == Device::Type::kCpu
        || (dtype != DataType::kBFloat16 && dtype != DataType::kFloat16)) {
        throw std::invalid_argument("Gemma 4 MoE requires accelerator BF16 or FP16 execution");
    }
}

template <class Op, class... Args>
void run(Runtime &runtime, const Args &...args) {
    execution::submit<Op>(runtime, device_only, Op::DefaultConfig(runtime.device().type()), args...);
}

Tensor filled_parameter(Runtime &runtime, const Shape &shape, DataType dtype, double value) {
    auto tensor = Tensor::empty_parameter(runtime, shape, dtype);
    run<infini::ops::Fill>(runtime, tensor, value, tensor);
    return tensor;
}

Tensor multiply(Runtime &runtime, const Tensor &left, const Tensor &right) {
    auto output = Tensor::empty(runtime, left->shape(), left->dtype());
    run<infini::ops::Mul>(runtime, left, right, output);
    return output;
}

Tensor cast_tensor(Runtime &runtime, const Tensor &input, DataType dtype) {
    if (input->dtype() == dtype) {
        return input;
    }
    auto output = Tensor::empty(runtime, input->shape(), dtype);
    run<infini::ops::Cast>(runtime, input, output);
    return output;
}

} // namespace

Gemma4Router::Gemma4Router(Runtime &runtime, size_t hidden_size, const MoeConfig &config,
                           double rms_norm_eps, DataType dtype)
    : hidden_size_(hidden_size),
      num_experts_(config.num_experts),
      top_k_(config.top_k_experts),
      rms_norm_eps_(static_cast<float>(rms_norm_eps)),
      dtype_(dtype) {
    require_accelerator(runtime, dtype);
    proj_ = bind_child("proj", std::make_shared<layers::linear::ReplicatedLinear>(
                                   runtime, hidden_size_, num_experts_, false, dtype_));
    scale_ = bind_weight("scale", weights::Weight(runtime, {hidden_size_}, dtype_));
    per_expert_scale_ = bind_weight("per_expert_scale", weights::Weight(runtime, {num_experts_}, dtype_));
    unit_norm_scale_ = filled_parameter(runtime, {hidden_size_}, dtype_, 1.0);
    root_size_ = filled_parameter(runtime, {1}, dtype_, 1.0 / std::sqrt(static_cast<double>(hidden_size_)));
}

std::pair<Tensor, Tensor> Gemma4Router::forward(Runtime &runtime, const Tensor &hidden_states) const {
    require_accelerator(runtime, dtype_);
    if (!hidden_states || hidden_states->device() != runtime.device()
        || hidden_states->dtype() != dtype_ || hidden_states->ndim() != 2
        || hidden_states->size(0) == 0 || hidden_states->size(1) != hidden_size_) {
        throw std::invalid_argument("Gemma 4 router requires 2D [tokens, hidden_size] states on its device");
    }
    const auto tokens = hidden_states->size(0);

    auto normed = Tensor::empty(runtime, hidden_states->shape(), dtype_);
    run<infini::ops::RmsNorm>(runtime, hidden_states, unit_norm_scale_, rms_norm_eps_, normed);
    auto scaled = multiply(runtime, multiply(runtime, normed, scale_), root_size_);
    auto logits = proj_->forward(runtime, scaled);

    auto weights = Tensor::empty(runtime, {tokens, top_k_}, DataType::kFloat32);
    auto indices = Tensor::empty(runtime, {tokens, top_k_}, DataType::kInt32);
    auto scratch = Tensor::empty(runtime, {tokens, top_k_}, DataType::kInt32);
    infini::ops::TopkSoftmaxConfig topk_config{0.0F, 0.0F};
    topk_config.set_implementation_index(
        infini::ops::TopkSoftmax::DefaultConfig(runtime.device().type()).implementation_index());
    execution::submit<infini::ops::TopkSoftmax>(
        runtime, device_only, topk_config, logits, std::optional<Tensor>{}, std::optional<Tensor>{},
        true, weights, indices, scratch);

    auto expert_scale_table = cast_tensor(runtime, per_expert_scale_, DataType::kFloat32)->view({num_experts_, 1});
    auto selected_scales = Tensor::empty(runtime, {tokens, top_k_, 1}, DataType::kFloat32);
    run<infini::ops::Embedding>(runtime, indices, expert_scale_table, selected_scales);
    weights = multiply(runtime, weights, selected_scales->view({tokens, top_k_}));
    return {weights, indices};
}

Gemma4Experts::Gemma4Experts(Runtime &runtime, size_t hidden_size, const MoeConfig &config,
                             DataType dtype, const engine::distributed::RankInfo &rank,
                             const layers::moe::EPConfig &ep_config)
    : hidden_size_(hidden_size),
      num_experts_(config.num_experts),
      top_k_(config.top_k_experts),
      intermediate_size_(config.intermediate_size),
      dtype_(dtype),
      comm_(rank.comm) {
    require_accelerator(runtime, dtype);
    if (rank.tp_size <= 0 || rank.tp_rank < 0 || rank.tp_rank >= rank.tp_size
        || (rank.tp_size > 1 && comm_ == nullptr)) {
        throw std::invalid_argument("Gemma 4 MoE experts require a valid communicator for multi-rank execution");
    }
    const bool use_explicit_ep = ep_config.backend != layers::moe::EPBackend::Disabled;
    ep_size_ = use_explicit_ep ? ep_config.ep_size : static_cast<size_t>(rank.tp_size);
    const size_t ep_rank = use_explicit_ep ? ep_config.ep_rank : static_cast<size_t>(rank.tp_rank);
    if (use_explicit_ep
        && (ep_size_ != static_cast<size_t>(rank.tp_size)
            || ep_rank != static_cast<size_t>(rank.tp_rank))) {
        throw std::invalid_argument("Gemma 4 MoE EP topology must match its TP communication group");
    }
    if (ep_size_ == 0 || num_experts_ % ep_size_ != 0) {
        throw std::invalid_argument("Gemma 4 MoE num_experts must be divisible by parallel rank count");
    }
    local_experts_ = num_experts_ / ep_size_;

    // Partition experts along dim 0 so each rank loads contiguous 3D slices
    // and reduces partial outputs with one AllReduce per layer.
    gate_up_proj_ = bind_weight(
        "gate_up_proj",
        weights::Weight(runtime, {num_experts_, 2 * intermediate_size_, hidden_size_},
                        dtype_, 0, ep_rank, ep_size_));
    down_proj_ = bind_weight(
        "down_proj",
        weights::Weight(runtime, {num_experts_, hidden_size_, intermediate_size_},
                        dtype_, 0, ep_rank, ep_size_));

    if (ep_size_ > 1) {
        std::vector<int32_t> map(num_experts_, -1);
        const size_t start = ep_rank * local_experts_;
        for (size_t i = 0; i < local_experts_; ++i) {
            map[start + i] = static_cast<int32_t>(i);
        }
        expert_map_ = Tensor::empty_parameter(runtime, {num_experts_}, DataType::kInt32);
        runtime.memcpyH2D(expert_map_->data(), map.data(), expert_map_->nbytes(), false);
    }
}

Tensor Gemma4Experts::forward(Runtime &runtime, const Tensor &hidden_states,
                              const Tensor &topk_weights, const Tensor &topk_ids) const {
    require_accelerator(runtime, dtype_);
    if (!hidden_states || hidden_states->device() != runtime.device()
        || hidden_states->dtype() != dtype_ || hidden_states->ndim() != 2
        || hidden_states->size(0) == 0 || hidden_states->size(1) != hidden_size_) {
        throw std::invalid_argument("Gemma 4 MoE experts require 2D [tokens, hidden_size] states on its device");
    }
    const auto tokens = hidden_states->size(0);
    if (!topk_weights || !topk_ids || topk_weights->device() != runtime.device()
        || topk_ids->device() != runtime.device()
        || topk_weights->dtype() != DataType::kFloat32 || topk_ids->dtype() != DataType::kInt32
        || topk_weights->shape() != Shape{tokens, top_k_}
        || topk_ids->shape() != Shape{tokens, top_k_}) {
        throw std::invalid_argument("Gemma 4 MoE routing tensors must be [tokens, top_k] FP32 weights and int32 IDs");
    }

    const size_t pairs = checked_product(tokens, top_k_);
    const size_t align_experts = local_experts_ + 1;
    const size_t max_tokens_padded = pairs < align_experts
                                       ? checked_product(pairs, kAlignBlockSize)
                                       : pairs + checked_product(align_experts, kAlignBlockSize - 1);
    const size_t sorted_capacity = ((max_tokens_padded + 3) / 4) * 4;
    const size_t max_blocks = (max_tokens_padded + kAlignBlockSize - 1) / kAlignBlockSize;

    auto sorted_token_ids = Tensor::empty(runtime, {sorted_capacity}, DataType::kInt32);
    auto expert_ids = Tensor::empty(runtime, {max_blocks}, DataType::kInt32);
    auto num_tokens_post_padded = Tensor::empty(runtime, {1}, DataType::kInt32);
    const auto expert_map = expert_map_ ? std::optional<Tensor>{expert_map_} : std::nullopt;

    run<infini::ops::MoeAlignBlockSize>(
        runtime, topk_ids, expert_map, static_cast<int64_t>(local_experts_),
        static_cast<int64_t>(kAlignBlockSize), sorted_token_ids, expert_ids, num_tokens_post_padded);

    auto output = Tensor::empty(runtime, hidden_states->shape(), dtype_);
    const std::optional<Tensor> no_bias;
    const std::string activation{"gelu_pytorch_tanh"};
    run<infini::ops::MoeFusedDense>(
        runtime, output, hidden_states, gate_up_proj_, down_proj_, topk_weights, topk_ids,
        sorted_token_ids, expert_ids, num_tokens_post_padded, kAlignBlockSize,
        no_bias, no_bias, activation);

    if (ep_size_ > 1) {
        engine::distributed::allreduce_(runtime, output, output, infinicclSum, comm_);
    }
    return output;
}

} // namespace infinilm::models::gemma4
