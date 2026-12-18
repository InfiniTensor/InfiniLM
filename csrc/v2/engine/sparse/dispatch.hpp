#pragma once
#include "engine/distributed/communication_group.hpp"
#include "engine/rank_barrier.hpp"
#include "layers/moe/runner/cuda_fused_moe_runner.hpp"
#include <functional>
#include <tuple>

namespace infinilm::v2 {
// One workspace per rank, reused by all its MoE layers on one stream.
struct SparseDispatch {
    using Tensor = runtime::Tensor;
    ::infinilm::engine::RankBarrier *barrier;
    infinicclComm_t attention;
    layers::moe::CudaFusedMoeRunner runner;
    layers::moe::MoeWorkspace workspace;
    size_t experts, k, intermediate;
    const struct GroupedProvider *grouped;
    SparseDispatch(::infinilm::engine::RankBarrier *barrier, infinicclComm_t attention, size_t experts,
                   size_t k, size_t hidden, size_t intermediate, size_t tile, bool grouped_experts);
    Tensor forward(runtime::Runtime &rt, const struct ExpertParallel &ep, const Tensor &local,
                   const std::function<std::tuple<Tensor, Tensor>(const Tensor &)> &gate,
                   const layers::moe::MoeWeights &weights);
};
} // namespace infinilm::v2
