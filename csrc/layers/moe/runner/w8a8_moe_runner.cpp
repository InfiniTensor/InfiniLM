#include "cuda_fused_moe_runner.hpp"

#include "execution/submit.hpp"

#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <vector>

namespace infinilm::layers::moe {
namespace {
using runtime::DataType;
using runtime::Runtime;
using runtime::Tensor;
namespace ops = infini::ops;

Tensor project(Runtime &runtime, const Tensor &input, const Tensor &weight, const Tensor &weight_scale,
               const std::vector<int64_t> &offsets) {
    const auto device = runtime.device().type();
    const size_t rows = input->size(0);
    auto packed = Tensor::empty(runtime, input->shape(), DataType::kInt8);
    auto scales = Tensor::empty(runtime, {rows, 1}, DataType::kFloat32);
    execution::submit<ops::PerChannelQuantI8>(runtime, ops::PerChannelQuantI8::DefaultConfig(device), input, packed, scales);
    INFINILM_TRACE_OP(PerChannelQuantI8, input);
    auto result = Tensor::empty(runtime, {rows, weight->size(1)}, input->dtype());
    execution::submit<ops::I8GroupedGemm>(runtime, ops::I8GroupedGemm::DefaultConfig(device),
                                          packed, weight, scales, weight_scale, offsets, result);
    INFINILM_TRACE_OP(I8GroupedGemm, result);
    return result;
}
} // namespace

CombineInput CudaFusedMoeRunner::run_w8a8(Runtime &runtime, const DispatchOutput &input, const MoeWeights &weights) const {
    const auto &hidden = input.hidden_states;
    const auto &ids = input.topk_output.topk_ids;
    const auto &scores = input.topk_output.topk_weights;
    const auto device = runtime.device().type();
    if (runtime.isGraphRecording() || device != runtime::Device::Type::kMoore || input.format != DispatchOutputFormat::Standard
        || input.expert_map || weights.packed_b13 || weights.packed_b2) {
        throw std::invalid_argument("Routed W8A8 experts require eager Moore execution with standard dispatch and bias-free weights.");
    }
    if (!scores || scores->device() != runtime.device() || !scores->is_contiguous()
        || ids->dtype() != DataType::kInt32 || scores->dtype() != DataType::kFloat32
        || ids->ndim() != 2 || !ids->is_contiguous() || scores->shape() != ids->shape()
        || hidden->ndim() != 2 || hidden->size(1) != hidden_size_ || hidden->size(0) != ids->size(0) || ids->size(1) == 0
        || ids->numel() > std::numeric_limits<int32_t>::max()) {
        throw std::invalid_argument("Invalid W8A8 expert inputs or routing tensors.");
    }
    const size_t tokens = hidden->size(0), width = hidden->size(1), routes = ids->numel(), topk = ids->size(1);
    auto output = Tensor::empty(runtime, hidden->shape(), hidden->dtype());
    if (routes == 0) {
        return {CombineInputFormat::Standard, output, input.topk_output, {}};
    }

    // Compact active routes by expert. The inverse restores the router's top-k order.
    std::vector<int32_t> experts(routes);
    runtime.memcpyD2H(experts.data(), ids->data(), ids->nbytes());
    std::vector<int64_t> offsets(num_local_experts_ + 1, 0);
    for (const auto expert : experts) {
        if (expert < 0 || static_cast<size_t>(expert) >= num_local_experts_) {
            throw std::out_of_range("W8A8 route references an invalid local expert.");
        }
        ++offsets[expert + 1];
    }
    std::partial_sum(offsets.begin(), offsets.end(), offsets.begin());
    auto next = offsets;
    std::vector<int32_t> indices(2 * routes);
    for (size_t route = 0; route < routes; ++route) {
        const size_t row = next[experts[route]]++;
        indices[row] = static_cast<int32_t>(route / topk);
        indices[routes + route] = static_cast<int32_t>(row);
    }
    auto permutation = Tensor::empty(runtime, {2 * routes}, DataType::kInt32);
    runtime.memcpyH2D(permutation->data(), indices.data(), permutation->nbytes(), false);
    auto packed = Tensor::empty(runtime, {routes, width}, hidden->dtype());
    execution::submit<ops::Embedding>(runtime, ops::Embedding::DefaultConfig(device),
                                      permutation->narrow({{0, 0, routes}}), hidden, packed);
    auto gate_up = project(runtime, packed, weights.packed_w13, weights.packed_w13_scale, offsets);
    auto activated = Tensor::empty(runtime, {routes, intermediate_size_per_partition_}, hidden->dtype());
    execution::submit<ops::SiluAndMul>(runtime, ops::SiluAndMul::DefaultConfig(device), gate_up, activated);
    auto down = project(runtime, activated, weights.packed_w2, weights.packed_w2_scale, offsets);

    auto ordered = packed->view({tokens, topk, width});
    execution::submit<ops::Embedding>(runtime, ops::Embedding::DefaultConfig(device),
                                      permutation->narrow({{0, routes, routes}})->view({tokens, topk}), down, ordered);
    auto ordered_fp32 = Tensor::empty(runtime, ordered->shape(), DataType::kFloat32);
    execution::submit<ops::Cast>(runtime, ops::Cast::DefaultConfig(device), ordered, ordered_fp32);
    auto weighted = Tensor::empty(runtime, ordered->shape(), DataType::kFloat32);
    execution::submit<ops::Mul>(runtime, ops::Mul::DefaultConfig(device), ordered_fp32, scores->view({tokens, topk, 1}), weighted);
    auto sum = Tensor::empty(runtime, hidden->shape(), DataType::kFloat32);
    execution::submit<ops::Sum>(runtime, ops::Sum::DefaultConfig(device), weighted,
                                std::optional<std::vector<int64_t>>{{1}}, false, std::optional<DataType>{}, sum);
    execution::submit<ops::Cast>(runtime, ops::Cast::DefaultConfig(device), sum, output);
    return {CombineInputFormat::Standard, output, input.topk_output, {}};
}

} // namespace infinilm::layers::moe
