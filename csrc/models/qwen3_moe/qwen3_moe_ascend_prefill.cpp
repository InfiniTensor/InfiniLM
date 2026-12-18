#include "qwen3_moe_sparse_moe_block.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "ascend_ops.hpp"
#include "runtime/runtime.hpp"

#include <base/cast.h>

#include <algorithm>
#include <stdexcept>
#include <vector>

namespace infinilm::models::qwen3_moe {

#ifdef INFINILM_QWEN3_MOE_EP_OPS
infinilm::runtime::Tensor Qwen3MoeSparseMoeBlock::forward_prefill(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &tokens,
    const infinilm::runtime::Tensor &scores,
    const infinilm::runtime::Tensor &ids,
    const layers::moe::MoeWeights &weights) const {
    using namespace infinilm::runtime;
    const size_t ranks = static_cast<size_t>(ep_size_);
    const size_t rank = static_cast<size_t>(ep_rank_);
    const size_t experts = static_cast<size_t>(expert_count_);
    const size_t local_experts = experts / ranks;
    const size_t assignments = ids->numel();
    const size_t hidden = tokens->size(1);
    const auto dtype = tokens->dtype();
    const auto device = runtime.device().type();

    auto all_ids = Tensor::empty(runtime, {ranks * ids->size(0), ids->size(1)}, DataType::kInt32);
    engine::distributed::allgather_(runtime, all_ids, ids, ascend_comm_);
    std::vector<int32_t> host_ids(all_ids->numel());
    runtime.memcpyD2H(host_ids.data(), all_ids->data(), all_ids->nbytes());

    // Each source sends consecutive groups of tokens to the ranks that own
    // their selected experts. Every rank derives the same counts from the IDs.
    std::vector<int64_t> counts(ranks * experts);
    for (size_t source = 0; source < ranks; ++source) {
        for (size_t row = 0; row < assignments; ++row) {
            const auto id = host_ids[source * assignments + row];
            if (id < 0 || static_cast<size_t>(id) >= experts) {
                throw std::runtime_error("Ascend MoE router returned an invalid expert ID");
            }
            ++counts[source * experts + static_cast<size_t>(id)];
        }
    }
    std::vector<uint64_t> send_counts(ranks), send_offsets(ranks);
    std::vector<uint64_t> recv_counts(ranks), recv_offsets(ranks);
    std::vector<int64_t> local_counts(local_experts);
    std::vector<int32_t> local_ids;
    size_t send_rows = 0;
    size_t recv_rows = 0;
    for (size_t peer = 0; peer < ranks; ++peer) {
        send_offsets[peer] = send_rows * hidden;
        recv_offsets[peer] = recv_rows * hidden;
        size_t send = 0;
        size_t recv = 0;
        for (size_t expert = 0; expert < local_experts; ++expert) {
            send += counts[rank * experts + peer * local_experts + expert];
            const auto received = counts[peer * experts + rank * local_experts + expert];
            recv += received;
            local_counts[expert] += received;
            local_ids.insert(local_ids.end(), received, static_cast<int32_t>(expert));
        }
        send_counts[peer] = send * hidden;
        recv_counts[peer] = recv * hidden;
        send_rows += send;
        recv_rows += recv;
    }

    auto send = Tensor::empty(runtime, {assignments, hidden}, dtype);
    auto indices_to_send = Tensor::empty(runtime, {assignments}, DataType::kInt32);
    const auto permute = infini::ops::NpuMoeTokenPermute::DefaultConfig(device);
    const auto unpermute = infini::ops::NpuMoeTokenUnpermute::DefaultConfig(device);
    execution::submit<infini::ops::NpuMoeTokenPermute>(
        runtime, permute, tokens, ids, send, indices_to_send);

    // HCCL requires a backing buffer even on a rank receiving zero rows.
    auto recv = Tensor::empty(runtime, {std::max<size_t>(recv_rows, 1), hidden}, dtype);
    engine::distributed::alltoallv_hccl_(
        runtime, recv, send, send_counts, send_offsets, recv_counts, recv_offsets, ascend_comm_);

    Tensor return_send = recv;
    if (recv_rows != 0) {
        auto device_ids = Tensor::empty(runtime, {recv_rows}, DataType::kInt32);
        auto device_counts = Tensor::empty(runtime, {local_experts}, DataType::kInt64);
        runtime.memcpyH2D(device_ids->data(), local_ids.data(), device_ids->nbytes());
        runtime.memcpyH2D(device_counts->data(), local_counts.data(), device_counts->nbytes(), false);
        auto sorted = Tensor::empty(runtime, {recv_rows, hidden}, dtype);
        auto indices_to_experts = Tensor::empty(runtime, {recv_rows}, DataType::kInt32);
        execution::submit<infini::ops::NpuMoeTokenPermute>(
            runtime, permute, recv, device_ids, sorted, indices_to_experts);
        auto projected = compute_experts(runtime, sorted, device_counts, weights);
        return_send = Tensor::empty(runtime, {recv_rows, hidden}, dtype);
        execution::submit<infini::ops::NpuMoeTokenUnpermute>(
            runtime, unpermute, projected, indices_to_experts,
            std::optional<Tensor>{}, return_send);
    }

    auto returned = Tensor::empty(runtime, {assignments, hidden}, dtype);
    engine::distributed::alltoallv_hccl_(
        runtime, returned, return_send, recv_counts, recv_offsets,
        send_counts, send_offsets, ascend_comm_);
    auto local_scores = Tensor::empty(runtime, scores->shape(), dtype);
    execution::submit<infini::ops::Cast>(
        runtime, infini::ops::Cast::DefaultConfig(device), scores, local_scores);
    auto combined = Tensor::empty(runtime, tokens->shape(), dtype);
    execution::submit<infini::ops::NpuMoeTokenUnpermute>(
        runtime, unpermute, returned, indices_to_send,
        std::optional<Tensor>{local_scores}, combined);
    return combined;
}

#endif

} // namespace infinilm::models::qwen3_moe
