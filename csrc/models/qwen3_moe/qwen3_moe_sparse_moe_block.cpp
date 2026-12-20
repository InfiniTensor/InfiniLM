#include "qwen3_moe_sparse_moe_block.hpp"
#include "../models_registry.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "ascend_ops.hpp"
#include "../../layers/mlp/fused_activation.hpp"
#include <base/fill.h>
#ifdef INFINILM_QWEN3_MOE_EP_OPS
#include <hccl_comm_name.h>
#endif
#include <algorithm>

#include "../../layers/moe/ep/ep_config.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <exception>
#include <string_view>
#include <stdexcept>
#include <string>

namespace infinilm::models::qwen3_moe {

Qwen3MoeSparseMoeBlock::Qwen3MoeSparseMoeBlock(infinilm::runtime::Runtime &runtime,
                                               std::shared_ptr<config::ModelConfig> model_config, size_t layer_idx,
                                               const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                                               const layers::moe::EPConfig &ep_config) {
    (void)attention_backend;
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        gate_ = this->bind_child("gate", std::make_shared<Qwen3MoeTopKRouter>(runtime, model_config, rank_info, ep_config));
        experts_ = this->bind_child("experts", std::make_shared<Qwen3MoeExperts>(runtime, model_config, rank_info, ep_config, layer_idx));
        if (runtime.device().type() == infinilm::runtime::Device::Type::kAscend
            && ep_config.backend != layers::moe::EPBackend::Disabled) {
#ifndef INFINILM_QWEN3_MOE_EP_OPS
            throw std::runtime_error("Ascend expert parallelism requires the Qwen3 MoE InfiniOps profile");
#else
            const auto backend = runtime.device().type();
            if (infini::ops::NpuGroupedMatmul::active_implementation_indices(backend).empty()
                || infini::ops::NpuMoeGatingTopK::active_implementation_indices(backend).empty()) {
                throw std::runtime_error("Missing Ascend grouped matmul or router provider");
            }
            ep_size_ = ep_config.ep_size;
            ep_rank_ = ep_config.ep_rank;
            expert_count_ = model_config->get<int64_t>("num_experts");
            top_k_ = model_config->get<size_t>("num_experts_per_tok");
            if (ep_size_ <= 1 || ep_size_ != rank_info.tp_size || ep_rank_ != rank_info.tp_rank
                || expert_count_ % ep_size_ != 0 || !rank_info.comm) {
                throw std::invalid_argument("Ascend Qwen3 MoE requires equal, intra-node TP and EP groups");
            }
            ascend_comm_ = rank_info.comm;
            char group[128]{};
            if (infinicclGetHcclCommName(ascend_comm_, group, sizeof(group)) != infinicclSuccess) {
                throw std::runtime_error("Cannot query the Ascend MoE HCCL group name");
            }
            ascend_group_ = group;
#endif
        } else {
            fused_moe_ = this->bind_child("fused_moe", std::make_shared<layers::moe::FusedMoE>(runtime, model_config, rank_info, ep_config, layer_idx));
        }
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

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &hidden_states) const {
    gate_->validate_runtime(runtime, hidden_states, !ascend_group_.empty());
    if (!ascend_group_.empty()) {
#ifdef INFINILM_QWEN3_MOE_EP_OPS
        return forward_ascend(runtime, hidden_states);
#else
        throw std::logic_error("Ascend EP operators unavailable");
#endif
    }
    const auto weights = experts_->moe_weights(runtime);
    ASSERT(hidden_states->ndim() == 3);
    const auto shape = hidden_states->shape();
    infinilm::runtime::Tensor flattened, routing_weights, selected_experts, borrowed, independent, result;
    infinilm::layers::moe::TopKOutput topk;
    try {
        flattened = hidden_states->view({shape[0] * shape[1], shape[2]});
        std::tie(routing_weights, selected_experts) = gate_->forward(runtime, flattened);
        topk = {routing_weights, selected_experts, infinilm::runtime::Tensor()};
        borrowed = fused_moe_->forward(runtime, flattened, topk, weights);
        independent = infinilm::runtime::Tensor::empty(runtime, borrowed->shape(), borrowed->dtype());
        independent->copy_from(runtime, borrowed);
        result = independent->view({shape[0], shape[1], shape[2]});
        runtime.syncStream();
        return result;
    } catch (...) {
        if (runtime.isGraphRecording()) {
            runtime.cancelGraphRecording();
            if (runtime.isGraphRecording()) {
                std::terminate();
            }
        }
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

#ifdef INFINILM_QWEN3_MOE_EP_OPS
infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward_ascend(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &hidden_states) const {
    using namespace infinilm::runtime;
    const auto shape = hidden_states->shape();
    if (shape.size() != 3) {
        throw std::invalid_argument("Ascend Qwen3 MoE requires [batch, tokens, hidden]");
    }
    const size_t tokens = shape[0] * shape[1];
    if (tokens == 0) return hidden_states;
    const size_t hidden = shape[2];
    const size_t ranks = static_cast<size_t>(ep_size_);
    const size_t rows = (tokens + ranks - 1) / ranks;
    const size_t begin = static_cast<size_t>(ep_rank_) * rows;
    const size_t valid = begin < tokens ? std::min(rows, tokens - begin) : 0;
    const size_t local_experts = static_cast<size_t>(expert_count_) / ranks;
    const size_t expanded_rows = ranks * rows * std::min(top_k_, local_experts);
    const auto dtype = hidden_states->dtype();
    const auto dev = runtime.device().type();
    const auto weights = experts_->moe_weights(runtime);
    const auto flat = hidden_states->view({tokens, hidden});

    // Each shard contributes a partial down projection. One all-reduce
    // combines both expert and channel partitions, including during prefill.
    const auto &layout = experts_->ascend_layout();
    const auto *setting = std::getenv("INFINILM_ASCEND_LOCAL_MOE");
    const std::string_view local = setting ? setting : "";
    if (dtype == DataType::kBFloat16 && (experts_->quantized() || layout.shards > 1 || local == "all" || (tokens <= 16 && local == "1"))) {
        auto [scores, ids] = gate_->forward_ascend(runtime, flat);
        const size_t assignments = tokens * top_k_;
        auto expanded = Tensor::empty(runtime, {assignments, hidden}, dtype);
        auto indices = Tensor::empty(runtime, {assignments}, DataType::kInt32);
        auto counts = Tensor::empty(runtime, {layout.placement.local_num_experts}, DataType::kInt64);
        execution::submit<infini::ops::NpuMoeInitRoutingV2>(
            runtime, infini::ops::NpuMoeInitRoutingV2::DefaultConfig(dev),
            flat, ids, expert_count_, static_cast<int64_t>(layout.placement.local_expert_start),
            expanded, indices, counts);
        auto projected = compute_experts(runtime, expanded, counts, weights);
        auto result = Tensor::empty(runtime, {tokens, hidden}, dtype);
        execution::submit<infini::ops::NpuMoeFinalizeRouting>(
            runtime, infini::ops::NpuMoeFinalizeRouting::DefaultConfig(dev),
            projected->view({tokens, top_k_, hidden}), indices, scores, result);
        engine::distributed::allreduce_(runtime, result, result, infinicclSum, ascend_comm_);
        return result->view(shape);
    }

    Tensor tokens_local;
    const auto fill = infini::ops::Fill::DefaultConfig(dev);
    if (valid == rows) {
        tokens_local = flat->narrow({{0, begin, rows}});
    } else {
        tokens_local = Tensor::empty(runtime, {rows, hidden}, dtype);
        execution::submit<infini::ops::Fill>(
            runtime, fill, tokens_local, 0.0, tokens_local);
        if (valid != 0) {
            tokens_local->narrow({{0, 0, valid}})->copy_from(
                runtime, flat->narrow({{0, begin, valid}}));
        }
    }

    auto [scores, ids] = gate_->forward_ascend(runtime, tokens_local);
    auto gathered = Tensor::empty(runtime, {ranks * rows, hidden}, dtype);
    // Capture up to 16 decode tokens on TP8, matching the two-token MC2
    // capacity per EP rank. Larger prefills use AllToAllV.
    if (rows > 2) {
        if (runtime.isGraphRecording()) {
            throw std::logic_error("Ascend Qwen3 MoE captures only the MC2 decode path");
        }
        auto combined = forward_prefill(runtime, tokens_local, scores, ids, weights);
        engine::distributed::allgather_(runtime, gathered, combined, ascend_comm_);
        return gathered->narrow({{0, 0, tokens}})->view(shape);
    }

    auto mask = Tensor::empty(runtime, {rows}, DataType::kBool);
    execution::submit<infini::ops::Fill>(runtime, fill, mask, valid == rows ? 1.0 : 0.0, mask);
    if (valid != 0 && valid != rows) {
        auto active = mask->narrow({{0, 0, valid}});
        execution::submit<infini::ops::Fill>(runtime, fill, active, 1.0, active);
    }
    auto expanded = Tensor::empty(runtime, {expanded_rows, hidden}, dtype);
    auto dynamic_scales = Tensor::empty(runtime, {expanded_rows}, DataType::kFloat32);
    constexpr size_t assist_elements_per_row = 128;
    auto assist = Tensor::empty(runtime, {expanded_rows * assist_elements_per_row}, DataType::kInt32);
    auto groups = Tensor::empty(runtime, {local_experts}, DataType::kInt64);
    auto ep_counts = Tensor::empty(runtime, {ranks * local_experts}, DataType::kInt32);
    auto tp_counts = Tensor::empty(runtime, {1}, DataType::kInt32);
    auto scales = Tensor::empty(runtime, {expanded_rows}, DataType::kFloat32);
    execution::submit<infini::ops::NpuMoeDistributeDispatchV2>(
        runtime, infini::ops::NpuMoeDistributeDispatchV2::DefaultConfig(dev),
        tokens_local, ids, mask, ascend_group_, ep_size_, ep_rank_,
        expert_count_, expanded, dynamic_scales, assist, groups, ep_counts,
        tp_counts, scales);

    auto projected = compute_experts(runtime, expanded, groups, weights);

    auto combined = Tensor::empty(runtime, {rows, hidden}, dtype);
    execution::submit<infini::ops::NpuMoeDistributeCombineV2>(
        runtime, infini::ops::NpuMoeDistributeCombineV2::DefaultConfig(dev),
        projected, ids, assist, ep_counts, scores, tp_counts, mask, scales,
        ascend_group_, ep_size_, ep_rank_, expert_count_, combined);

    engine::distributed::allgather_(runtime, gathered, combined, ascend_comm_, true);
    return gathered->narrow({{0, 0, tokens}})->view(shape);
}

infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::compute_experts(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tokens,
    const infinilm::runtime::Tensor &counts, const layers::moe::MoeWeights &weights) const {
    using namespace infinilm::runtime;
    const size_t rows = tokens->size(0);
    const size_t intermediate = experts_->intermediate_size();
    auto gate_up = Tensor::empty(runtime, {rows, 2 * intermediate}, tokens->dtype());
    auto activated = Tensor::empty(runtime, {rows, intermediate}, tokens->dtype());
    auto projected = Tensor::empty(runtime, tokens->shape(), tokens->dtype());
#ifdef INFINILM_QWEN3_MOE_W8A8
    if (experts_->quantized()) {
        const auto dev = runtime.device().type();
        const auto project = [&](const Tensor &input, const Tensor &weight,
                                 const Tensor &scale, Tensor &output) {
            auto packed = Tensor::empty(runtime, input->shape(), DataType::kInt8);
            auto row_scale = Tensor::empty(runtime, {rows}, DataType::kFloat32);
            execution::submit<infini::ops::DynamicQuantI8>(
                runtime, infini::ops::DynamicQuantI8::DefaultConfig(dev),
                input, packed, row_scale);
            execution::submit<infini::ops::MoeGroupedMatmul>(
                runtime, infini::ops::MoeGroupedMatmul::DefaultConfig(dev),
                packed, weight, std::optional<Tensor>{scale},
                std::optional<Tensor>{row_scale}, counts, int64_t{1}, output);
        };
        project(tokens, weights.packed_w13, experts_->gate_up_scale(), gate_up);
        layers::mlp::packed_activation_into(runtime, activated, gate_up);
        project(activated, weights.packed_w2, experts_->down_scale(), projected);
        return projected;
    }
#endif
    const auto config = infini::ops::NpuGroupedMatmul::DefaultConfig(runtime.device().type());
    execution::submit<infini::ops::NpuGroupedMatmul>(
        runtime, config, tokens, weights.packed_w13, counts, gate_up);
    layers::mlp::packed_activation_into(runtime, activated, gate_up);
    execution::submit<infini::ops::NpuGroupedMatmul>(
        runtime, config, activated, weights.packed_w2, counts, projected);
    return projected;
}

#endif

} // namespace infinilm::models::qwen3_moe
