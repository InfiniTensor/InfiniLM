#include "cuda_fused_moe_runner.hpp"

#include "../../../execution/submit.hpp"
#include "runtime/dtype.hpp"
#include "runtime/runtime.hpp"
#include <base/cast.h>
#include <base/moe_decode_dense.h>
#include <base/w8a8_experts_infinilm.h>
#include <limits>

#include "cuda_fused_moe_runner_fail_stop.hpp"
#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>

#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>

namespace infinilm::layers::moe {

CudaFusedMoeRunner::CudaFusedMoeRunner(size_t num_local_experts,
                                       size_t hidden_size,
                                       size_t intermediate_size_per_partition,
                                       size_t align_block_size,
                                       bool fused_decode)
    : num_local_experts_(num_local_experts),
      hidden_size_(hidden_size),
      intermediate_size_per_partition_(intermediate_size_per_partition),
      align_block_size_(align_block_size),
      fused_decode_(fused_decode) {}

// Decode and other small batches do not need block alignment, the grouped GEMM
// setup or the shuffle: two kernels stream the selected experts' weights
// directly. Every check here is a shape/type fact known on the host, so the
// decision is identical while recording and while replaying a graph.
bool CudaFusedMoeRunner::can_fuse_decode(const DispatchOutput &dispatch_output,
                                         const MoeWeights &weights) const {
    const auto &hidden_states = dispatch_output.hidden_states;
    const auto &topk_output = dispatch_output.topk_output;
    const auto &ids = topk_output.topk_ids;
    const auto &topk_weights = topk_output.topk_weights;
    // CUDA MoeDecodeDense stages one FP16/BF16 hidden row in shared memory.
    constexpr size_t max_shared_bytes = 48 * 1024;
    return fused_decode_ && weights.has_packed_dense_weights()
        && !weights.packed_b13 && !weights.packed_b2 && !dispatch_output.expert_map
        && hidden_states && ids && topk_weights && hidden_states->ndim() == 2
        && !infini::ops::MoeDecodeDense::active_implementation_indices(hidden_states->device().type()).empty()
        && (hidden_states->dtype() == runtime::DataType::kFloat16 || hidden_states->dtype() == runtime::DataType::kBFloat16)
        && hidden_size_ <= max_shared_bytes / runtime::dsize(hidden_states->dtype())
        && hidden_states->size(0) > 0 && hidden_states->size(0) <= 16
        && hidden_states->size(1) == hidden_size_ && hidden_size_ % 256 == 0
        && intermediate_size_per_partition_ % 256 == 0
        && hidden_states->is_contiguous() && ids->ndim() == 2
        && ids->size(0) == hidden_states->size(0) && ids->size(1) > 0
        && ids->size(1) <= 32 && ids->dtype() == infinilm::runtime::DataType::kInt32
        && ids->is_contiguous() && topk_weights->shape() == ids->shape()
        && topk_weights->dtype() == infinilm::runtime::DataType::kFloat32
        && topk_weights->is_contiguous()
        && hidden_states->dtype() == weights.packed_w13->dtype()
        && weights.packed_w13->size(1) == 2 * intermediate_size_per_partition_
        && weights.packed_w13->size(2) == hidden_size_
        && weights.packed_w2->size(0) == num_local_experts_
        && weights.packed_w2->size(1) == hidden_size_
        && weights.packed_w2->size(2) == intermediate_size_per_partition_
        && weights.packed_w13->is_contiguous() && weights.packed_w2->is_contiguous();
}

namespace {

bool same_device(const infinilm::runtime::Tensor &tensor, const infinilm::runtime::Device &device) {
    return tensor && tensor->device().type() == device.type() && tensor->device().index() == device.index();
}

void ensure_tensor(infinilm::runtime::Runtime &runtime,
                   infinilm::runtime::Tensor &tensor,
                   const infinilm::runtime::Shape &shape,
                   infinilm::runtime::DataType dtype,
                   const infinilm::runtime::Device &device) {
    if (runtime.device().type() != device.type() || runtime.device().index() != device.index()) {
        throw std::invalid_argument("MoE workspace device differs from Runtime device");
    }
    if (!same_device(tensor, device) || tensor->dtype() != dtype || tensor->shape() != shape) {
        if (runtime.isGraphRecording()) {
            throw std::runtime_error("MoE runner workspace tensor was not initialized before graph capture");
        }
        tensor = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    }
}

std::string shape_to_string(const infinilm::runtime::Shape &shape) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < shape.size(); ++i) {
        if (i != 0) {
            oss << ", ";
        }
        oss << shape[i];
    }
    oss << "]";
    return oss.str();
}

void check_packed_weight_tensor(const infinilm::runtime::Tensor &tensor,
                                const std::string &name,
                                const infinilm::runtime::Device &device,
                                const infinilm::runtime::DataType dtype,
                                const infinilm::runtime::Shape &shape) {
    if (!tensor) {
        throw std::runtime_error("MoE fused dense core requires " + name);
    }
    if (tensor->device().type() != device.type() || tensor->device().index() != device.index()) {
        throw std::runtime_error("MoE fused dense core requires packed weights on the hidden_states device");
    }
    if (tensor->dtype() != dtype) {
        throw std::runtime_error("MoE fused dense core requires packed weights to have the same dtype as hidden_states");
    }
    if (tensor->shape() != shape) {
        throw std::runtime_error(
            "MoE fused dense core packed weight shape mismatch for " + name + ": expected " + shape_to_string(shape) + ", got " + shape_to_string(tensor->shape()));
    }
}

} // namespace

CombineInput CudaFusedMoeRunner::run(infinilm::runtime::Runtime &runtime,
                                     const DispatchOutput &dispatch_output,
                                     const MoeWeights &weights,
                                     MoeWorkspace &workspace) const {
    runtime.assertOwnerThread();
    if (!same_device(dispatch_output.hidden_states, runtime.device()) || !same_device(dispatch_output.topk_output.topk_ids, runtime.device())) {
        throw std::invalid_argument("MoE runner inputs must belong to Runtime device");
    }
    if (weights.packed_b13) {
        check_packed_weight_tensor(weights.packed_b13, "bias1", runtime.device(),
                                   dispatch_output.hidden_states->dtype(), {num_local_experts_, intermediate_size_per_partition_ * 2});
        if (!weights.packed_b13->is_contiguous()) {
            throw std::invalid_argument("MoE fused dense runner requires contiguous bias1");
        }
    }
    if (weights.packed_b2) {
        check_packed_weight_tensor(weights.packed_b2, "bias2", runtime.device(),
                                   dispatch_output.hidden_states->dtype(), {num_local_experts_, hidden_size_});
        if (!weights.packed_b2->is_contiguous()) {
            throw std::invalid_argument("MoE fused dense runner requires contiguous bias2");
        }
    }
    // Keep the routing/input owners alive throughout exception cleanup.
    // Owner/device prechecks above deliberately remain outside this catch.
    CudaFusedMoeRunnerInput runner_input;
    infinilm::runtime::Tensor route_ids;
    const bool recording = runtime.isGraphRecording();
    try {
        if (weights.packed_w13_scale || weights.packed_w2_scale) {
            using namespace infinilm::execution;
            using Op = infini::ops::W8a8ExpertsInfinilm;
            const auto &x = dispatch_output.hidden_states;
            const auto &topk = dispatch_output.topk_output;
            const auto type = runtime.device().type();
            if (type != infinilm::runtime::Device::Type::kHygon || dispatch_output.expert_map
                || weights.packed_b13 || weights.packed_b2 || !weights.has_packed_dense_weights()
                || !weights.packed_w13_scale || !weights.packed_w2_scale
                || !topk.topk_weights || topk.topk_ids->dtype() != infinilm::runtime::DataType::kInt32) {
                throw std::invalid_argument("Unsupported W8A8 MoE routing or packed weights");
            }
            ensure_tensor(runtime, workspace.fused_moe_output, x->shape(), x->dtype(), runtime.device());
            workspace.fused_moe_output_tokens_capacity = x->size(0);
            route_ids = infinilm::runtime::Tensor::empty(runtime, topk.topk_ids->shape(), infinilm::runtime::DataType::kInt64);
            submit<infini::ops::Cast>(runtime, infini::ops::Cast::DefaultConfig(type), topk.topk_ids, route_ids);
            // Qwen3 uses unclipped SwiGLU. The kernel requires a finite limit.
            constexpr double limit = std::numeric_limits<float>::max();
            submit<Op>(runtime, RecordingPolicy::DeviceOnly, Op::DefaultConfig(type),
                       x, topk.topk_weights, route_ids, weights.packed_w13, weights.packed_w13_scale,
                       weights.packed_w2, weights.packed_w2_scale, limit, std::optional<double>{1.0},
                       workspace.fused_moe_output);
            return CombineInput{CombineInputFormat::Standard, workspace.fused_moe_output, topk, MoeRoutingMetadata{}};
        }
        if (can_fuse_decode(dispatch_output, weights)) {
            const auto &topk_output = dispatch_output.topk_output;
            ensure_tensor(runtime, workspace.fused_moe_output, dispatch_output.hidden_states->shape(),
                          dispatch_output.hidden_states->dtype(), runtime.device());
            workspace.fused_moe_output_tokens_capacity = dispatch_output.hidden_states->shape()[0];
            infinilm::execution::submit<infini::ops::MoeDecodeDense>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::MoeDecodeDense::DefaultConfig(runtime.device().type()),
                dispatch_output.hidden_states, weights.packed_w13, weights.packed_w2, topk_output.topk_weights,
                topk_output.topk_ids, workspace.fused_moe_output);
            INFINILM_TRACE_OP(MoeDecodeDense, workspace.fused_moe_output);
            return CombineInput{
                CombineInputFormat::Standard,
                workspace.fused_moe_output,
                topk_output,
                MoeRoutingMetadata{},
            };
        }
        runner_input = prepare_runner_input(runtime, dispatch_output, workspace);
        auto runner_output = run_fused_core(runtime, runner_input, weights, workspace);
        return CombineInput{
            CombineInputFormat::Standard,
            runner_output.hidden_states,
            runner_input.topk_output,
            runner_input.routing_metadata,
        };
    } catch (...) {
        const auto first_error = std::current_exception();
        try {
            runtime.syncStream();
        } catch (...) {
            detail::fail_stop_unknown_runner_drain();
        }
        // Only successful real synchronization can reach cancel/rethrow.
        if (recording) {
            runtime.cancelGraphRecording();
        }
        std::rethrow_exception(first_error);
    }
}

CudaFusedMoeRunnerInput CudaFusedMoeRunner::prepare_runner_input(infinilm::runtime::Runtime &runtime,
                                                                 const DispatchOutput &dispatch_output,
                                                                 MoeWorkspace &workspace) const {
    const auto &topk_ids = dispatch_output.topk_output.topk_ids;
    const auto &topk_shape = topk_ids->shape();
    if (topk_shape.size() != 2) {
        throw std::runtime_error("MoE runner requires topk_ids to be a 2D tensor");
    }
    const size_t num_pairs = topk_shape[0] * topk_shape[1];
    const size_t block_size = align_block_size_;
    const size_t align_num_experts = num_local_experts_ + 1;
    const size_t max_num_tokens_padded = num_pairs < align_num_experts
                                           ? num_pairs * block_size
                                           : num_pairs + align_num_experts * (block_size - 1);
    const size_t sorted_token_ids_capacity = ((max_num_tokens_padded + 3) / 4) * 4;
    const size_t max_num_blocks = (max_num_tokens_padded + block_size - 1) / block_size;
    if (!workspace.sorted_token_ids || workspace.sorted_token_ids_capacity < sorted_token_ids_capacity) {
        if (runtime.isGraphRecording()) {
            throw std::runtime_error("MoE sorted_token_ids workspace was not initialized before graph capture");
        }
        workspace.sorted_token_ids = infinilm::runtime::Tensor::empty(
            runtime, {sorted_token_ids_capacity}, infinilm::runtime::DataType::kInt32);
        workspace.sorted_token_ids_capacity = sorted_token_ids_capacity;
    }
    if (!workspace.expert_ids || workspace.expert_ids_capacity < max_num_blocks) {
        if (runtime.isGraphRecording()) {
            throw std::runtime_error("MoE expert_ids workspace was not initialized before graph capture");
        }
        workspace.expert_ids = infinilm::runtime::Tensor::empty(
            runtime, {max_num_blocks}, infinilm::runtime::DataType::kInt32);
        workspace.expert_ids_capacity = max_num_blocks;
    }
    if (!workspace.num_tokens_post_padded) {
        if (runtime.isGraphRecording()) {
            throw std::runtime_error("MoE num_tokens_post_padded workspace was not initialized before graph capture");
        }
        workspace.num_tokens_post_padded = infinilm::runtime::Tensor::empty(
            runtime, {1}, infinilm::runtime::DataType::kInt32);
    }

    const auto expert_map = dispatch_output.expert_map
                              ? std::optional<infinilm::runtime::Tensor>{dispatch_output.expert_map}
                              : std::nullopt;
    infinilm::execution::submit<infini::ops::MoeAlignBlockSize>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::MoeAlignBlockSize::DefaultConfig(topk_ids->device().type()),
        topk_ids, expert_map, static_cast<int64_t>(num_local_experts_),
        static_cast<int64_t>(block_size), workspace.sorted_token_ids,
        workspace.expert_ids, workspace.num_tokens_post_padded);
    if (expert_map) {
        INFINILM_TRACE_OP(MoeAlignWithExpertMap, workspace.sorted_token_ids);
    } else {
        INFINILM_TRACE_OP(MoeAlign, workspace.sorted_token_ids);
    }
    return CudaFusedMoeRunnerInput{
        dispatch_output.hidden_states,
        dispatch_output.topk_output,
        MoeRoutingMetadata{
            workspace.sorted_token_ids,
            workspace.expert_ids,
            workspace.num_tokens_post_padded,
        },
    };
}

CudaFusedMoeRunnerOutput CudaFusedMoeRunner::run_fused_core(infinilm::runtime::Runtime &runtime,
                                                            const CudaFusedMoeRunnerInput &runner_input,
                                                            const MoeWeights &weights,
                                                            MoeWorkspace &workspace) const {
    if (!weights.has_packed_dense_weights()) {
        throw std::runtime_error("MoE fused dense runner requires load-time packed w13/w2 weights");
    }
    check_packed_weight_tensor(
        weights.packed_w13,
        "w13",
        runner_input.hidden_states->device(),
        runner_input.hidden_states->dtype(),
        {num_local_experts_, intermediate_size_per_partition_ * 2, hidden_size_});
    check_packed_weight_tensor(
        weights.packed_w2,
        "w2",
        runner_input.hidden_states->device(),
        runner_input.hidden_states->dtype(),
        {num_local_experts_, hidden_size_, intermediate_size_per_partition_});
    ensure_tensor(
        runtime,
        workspace.fused_moe_output,
        runner_input.hidden_states->shape(),
        runner_input.hidden_states->dtype(),
        runner_input.hidden_states->device());
    workspace.fused_moe_output_tokens_capacity = runner_input.hidden_states->shape()[0];
    const auto bias1 = weights.packed_b13
                         ? std::optional<infinilm::runtime::Tensor>{weights.packed_b13}
                         : std::nullopt;
    const auto bias2 = weights.packed_b2
                         ? std::optional<infinilm::runtime::Tensor>{weights.packed_b2}
                         : std::nullopt;
    infinilm::execution::submit<infini::ops::MoeFusedDense>(
        runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
        infini::ops::MoeFusedDense::DefaultConfig(workspace.fused_moe_output->device().type()),
        workspace.fused_moe_output,
        runner_input.hidden_states,
        weights.packed_w13,
        weights.packed_w2,
        runner_input.topk_output.topk_weights,
        runner_input.topk_output.topk_ids,
        runner_input.routing_metadata.sorted_token_ids,
        runner_input.routing_metadata.expert_ids,
        runner_input.routing_metadata.num_tokens_post_padded,
        align_block_size_,
        bias1,
        bias2);
    INFINILM_TRACE_OP(MoeFusedDense, workspace.fused_moe_output);
    return CudaFusedMoeRunnerOutput{
        workspace.fused_moe_output,
    };
}

} // namespace infinilm::layers::moe
