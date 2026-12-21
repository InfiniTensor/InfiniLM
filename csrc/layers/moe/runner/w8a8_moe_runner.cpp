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

#if defined(INFINI_OPS_HAS_MOE_GROUPED_MATMUL) && defined(INFINI_OPS_HAS_MOE_INIT_ROUTING_QUANT_V2_CUMULATIVE) \
    && defined(INFINI_OPS_HAS_SILU_AND_MUL_PER_BLOCK_QUANT)
#define INFINILM_HAS_QWEN_ROUTED_QUANT 1
#endif

Tensor project(Runtime &runtime, const Tensor &input, const Tensor &weight, const Tensor &weight_scale,
               const std::vector<int64_t> &offsets, const std::optional<Tensor> &device_offsets = std::nullopt,
               bool correct_residual = false) {
    const auto device = runtime.device().type();
    const size_t rows = input->size(0);
    auto packed = Tensor::empty(runtime, input->shape(), DataType::kInt8);
    auto scales = Tensor::empty(runtime, {rows, 1}, DataType::kFloat32);
    execution::submit<ops::PerChannelQuantI8>(runtime, ops::PerChannelQuantI8::DefaultConfig(device), input, packed, scales);
    INFINILM_TRACE_OP(PerChannelQuantI8, input);
    auto result = Tensor::empty(runtime, {rows, weight->size(1)}, input->dtype());
    if (device_offsets) {
        execution::submit<ops::GroupedInt8ScaledMm>(runtime, ops::GroupedInt8ScaledMm::DefaultConfig(device),
                                                    packed, weight, scales, weight_scale, device_offsets, result);
        INFINILM_TRACE_OP(GroupedInt8ScaledMm, result);
    } else {
        execution::submit<ops::I8GroupedGemm>(runtime, ops::I8GroupedGemm::DefaultConfig(device),
                                              packed, weight, scales, weight_scale, offsets, result);
        INFINILM_TRACE_OP(I8GroupedGemm, result);
    }
    if (correct_residual) {
        // Outliers can consume almost all of a row's dynamic range. Project the
        // remainder with its own INT8 scale and the same quantized weights.
        auto codes = Tensor::empty(runtime, input->shape(), DataType::kFloat32);
        auto approx = Tensor::empty(runtime, input->shape(), DataType::kFloat32);
        auto original = Tensor::empty(runtime, input->shape(), DataType::kFloat32);
        auto delta = Tensor::empty(runtime, input->shape(), DataType::kFloat32);
        auto residual = Tensor::empty(runtime, input->shape(), input->dtype());
        execution::submit<ops::Cast>(runtime, ops::Cast::DefaultConfig(device), packed, codes);
        execution::submit<ops::Mul>(runtime, ops::Mul::DefaultConfig(device), codes, scales, approx);
        execution::submit<ops::Cast>(runtime, ops::Cast::DefaultConfig(device), input, original);
        execution::submit<ops::Add>(runtime, ops::Add::DefaultConfig(device), original, approx, -1.0, delta);
        execution::submit<ops::Cast>(runtime, ops::Cast::DefaultConfig(device), delta, residual);
        auto correction = project(runtime, residual, weight, weight_scale, offsets, device_offsets);
        auto corrected = Tensor::empty(runtime, result->shape(), result->dtype());
        execution::submit<ops::Add>(runtime, ops::Add::DefaultConfig(device), result, correction, corrected);
        return corrected;
    }
    return result;
}
} // namespace

CombineInput CudaFusedMoeRunner::run_w8a8(Runtime &runtime, const DispatchOutput &input, const MoeWeights &weights) const {
    const auto &hidden = input.hidden_states;
    const auto &ids = input.topk_output.topk_ids;
    const auto &scores = input.topk_output.topk_weights;
    const auto device = runtime.device().type();
    if (device != runtime::Device::Type::kMoore || input.format != DispatchOutputFormat::Standard
        || input.expert_map || weights.packed_b13 || weights.packed_b2) {
        throw std::invalid_argument("Routed W8A8 experts require Moore execution with standard dispatch and bias-free weights.");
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

    // Both TP8 projections support compact device offsets throughout a
    // 4096-token prefill chunk. Keep other geometries on the original path.
    const bool qwen_device_routing = num_local_experts_ == 128 && width == 4096
                                && intermediate_size_per_partition_ == 192 && routes <= 32768;
    if (device == runtime::Device::Type::kMoore && width <= 16384 && intermediate_size_per_partition_ <= 8192
        && (routes <= 256 || qwen_device_routing) && num_local_experts_ <= 256 && hidden->dtype() == DataType::kBFloat16 && width % 16 == 0 && intermediate_size_per_partition_ % 16 == 0) {
        const std::optional<Tensor> none;
        auto offsets = Tensor::empty(runtime, {num_local_experts_ + 1}, DataType::kInt32);
        auto inverse = Tensor::empty(runtime, ids->shape(), DataType::kInt32);
        Tensor gate_up;
        Tensor down;
#if defined(INFINILM_HAS_QWEN_ROUTED_QUANT)
        const bool route_quant = qwen_device_routing && topk == 8 && !correct_gate_up_
                              && !ops::MoeInitRoutingQuantV2Cumulative::active_implementation_indices(device).empty()
                              && !ops::MoeGroupedMatmul::active_implementation_indices(device).empty()
                              && !ops::SiluAndMulPerBlockQuant::active_implementation_indices(device).empty();
        const bool cumulative = route_quant && routes > 8 && routes <= 256;
        auto ends = offsets->narrow({{0, 1, num_local_experts_}});
        auto project_codes = [&](const Tensor &codes, const Tensor &scales,
                                 const Tensor &weight, const Tensor &weight_scale) {
            auto result = Tensor::empty(runtime, {routes, weight->size(1)}, hidden->dtype());
            if (cumulative) {
                // Consume the routing kernel's inclusive ends without a separate
                // graph node for the leading zero of an exclusive offset table.
                using Matmul = ops::MoeGroupedMatmul;
                execution::submit<Matmul>(runtime, Matmul::DefaultConfig(device), codes, weight,
                                          std::optional<Tensor>{weight_scale}, std::optional<Tensor>{scales},
                                          ends, int64_t{0}, result);
            } else {
                execution::submit<ops::GroupedInt8ScaledMm>(runtime, ops::GroupedInt8ScaledMm::DefaultConfig(device),
                                                            codes, weight, scales, weight_scale,
                                                            std::optional<Tensor>{offsets}, result);
                INFINILM_TRACE_OP(GroupedInt8ScaledMm, result);
            }
            return result;
        };
        if (route_quant) {
            using Routing = ops::MoeInitRoutingQuantV2Cumulative;
            auto codes = Tensor::empty(runtime, {routes, width}, DataType::kInt8);
            auto scales = Tensor::empty(runtime, {routes}, DataType::kFloat32);
            if (!cumulative) {
                auto first = offsets->narrow({{0, 0, 1}});
                execution::submit<ops::Fill>(runtime, ops::Fill::DefaultConfig(device), first, 0.0, first);
            }
            execution::submit<Routing>(runtime, Routing::DefaultConfig(device), hidden, ids, codes,
                                       inverse->view({routes}), ends, scales);
            gate_up = project_codes(codes, scales, weights.packed_w13, weights.packed_w13_scale);
        } else
#endif
        {
            auto packed = Tensor::empty(runtime, {routes, width}, hidden->dtype());
            execution::submit<ops::MoePermute>(runtime, ops::MoePermute::DefaultConfig(device),
                                               hidden, ids, none, int64_t{0}, none, packed, offsets, inverse, none, none);
            gate_up = project(runtime, packed, weights.packed_w13, weights.packed_w13_scale, {}, offsets, correct_gate_up_);
        }
#if defined(INFINILM_HAS_QWEN_ROUTED_QUANT)
        if (qwen_device_routing && !ops::SiluAndMulPerBlockQuant::active_implementation_indices(device).empty()) {
            using Activate = ops::SiluAndMulPerBlockQuant;
            auto codes = Tensor::empty(runtime, {routes, intermediate_size_per_partition_}, DataType::kInt8);
            auto scales = Tensor::empty(runtime, {routes, 1}, DataType::kFloat32);
            execution::submit<Activate>(runtime, Activate::DefaultConfig(device), gate_up, none,
                                        int64_t{192}, DataType::kInt8, false, codes, scales);
            down = project_codes(codes, scales, weights.packed_w2, weights.packed_w2_scale);
        } else
#endif
        {
            auto activated = Tensor::empty(runtime, {routes, intermediate_size_per_partition_}, hidden->dtype());
            execution::submit<ops::SiluAndMul>(runtime, ops::SiluAndMul::DefaultConfig(device), gate_up, activated);
            down = project(runtime, activated, weights.packed_w2, weights.packed_w2_scale, {}, offsets);
        }
        execution::submit<ops::MoeUnpermute>(runtime, ops::MoeUnpermute::DefaultConfig(device),
                                             down, std::optional<Tensor>{scores}, inverse, none, output);
        return {CombineInputFormat::Standard, output, input.topk_output, {}};
    }
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument("W8A8 graph replay requires device-resident expert routing.");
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
    auto gate_up = project(runtime, packed, weights.packed_w13, weights.packed_w13_scale, offsets, std::nullopt, correct_gate_up_);
    auto activated = Tensor::empty(runtime, {routes, intermediate_size_per_partition_}, hidden->dtype());
    execution::submit<ops::SiluAndMul>(runtime, ops::SiluAndMul::DefaultConfig(device), gate_up, activated);
    auto down = project(runtime, activated, weights.packed_w2, weights.packed_w2_scale, offsets);

    // Reduce directly from expert order without two FP32 [tokens, topk, width] buffers.
    if (device == runtime::Device::Type::kMoore && routes <= 65535 && width <= 16384 && hidden->dtype() == DataType::kBFloat16) {
        auto inverse = permutation->narrow({{0, routes, routes}})->view({tokens, topk});
        execution::submit<ops::MoeUnpermute>(runtime, ops::MoeUnpermute::DefaultConfig(device),
                                             down, std::optional<Tensor>{scores}, inverse, std::optional<Tensor>{}, output);
        return {CombineInputFormat::Standard, output, input.topk_output, {}};
    }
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
