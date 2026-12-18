#include "expert_parallel.hpp"
#include "execution/graph/graph.hpp"
#include "execution/submit.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <cstdlib>
#include <infini/rt/device_guard.h>
#include <numeric>
#include <stdexcept>

namespace infinilm::v2 {

void ExpertParallel::forward_idle(runtime::Runtime &rt) const {
    if (!idle() || idle_layers.empty()) {
        throw std::logic_error("invalid idle EP plan");
    }
    for (const auto &[_, forward] : idle_layers) {
        forward(rt);
    }
}

runtime::Tensor ExpertParallel::gather(runtime::Runtime &rt, const runtime::Tensor &local) const {
    if (tokens.empty()) {
        return local; // EP without DP attention.
    }
    const auto total = std::accumulate(tokens.begin(), tokens.end(), size_t{0});
    if (!total || tokens.size() * attention_tp != static_cast<size_t>(rank.tp_size)
        || (idle() ? bool(local) : (!local || local->size(0) != tokens.at(replica) || local->size(1) != hidden_size || local->dtype() != dtype || !local->is_contiguous()))) {
        throw std::logic_error("invalid V2 attention replica layout");
    }
    auto packed = runtime::Tensor::empty(rt, {total, hidden_size}, dtype);
    // Each attention TP lane holds the same activations. With equal replica
    // lengths, each lane contributes a disjoint contiguous slice. World rank
    // order reconstructs the packed DP rows without padding or a staging copy.
    if (packed->numel() % rank.tp_size == 0 && std::all_of(tokens.begin(), tokens.end(), [this](size_t n) { return n == tokens.front(); })) {
        const size_t elements = local->numel() / attention_tp;
        const size_t lane = rank.tp_rank % attention_tp;
        auto slice = local->view({local->numel()})->narrow({{0, lane * elements, elements}});
        if (rt.isGraphRecording()) {
            // The generic allgather is marked host-only. This fixed-shape EP
            // path replays on all peers in lockstep with stable storage.
            using namespace execution::graph;
            rt.addGraphOperator(std::make_shared<RecordedCall>(
                [owner = rt.shared_from_this(), out = GraphTensor(rt, packed), in = GraphTensor(rt, slice), comm = rank.comm]() mutable {
                    // Graph instantiation still reports "recording". Do not
                    // re-enter a dispatcher that would append another call.
                    owner->assertOwnerThread();
                    infini::rt::DeviceGuard guard{owner->device().type(), owner->device().index()};
                    if (!guard.active() || !owner->ownerDrainFailStopEnabled()) {
                        throw std::logic_error("invalid V2 EP capture owner");
                    }
                    // Like submitNow, fail-stop once a collective is posted.
                    try {
                        if (infinicclAllGather(in->data(), out->data(), in->nbytes(), infinicclUInt8, comm, reinterpret_cast<void *>(owner->stream())) != infinicclSuccess) {
                            std::_Exit(86);
                        }
                    } catch (...) {
                        std::_Exit(86);
                    }
                },
                true));
        } else {
            ::infinilm::engine::distributed::allgather_(rt, packed, slice, rank.comm);
        }
        return packed;
    }

    if (rt.isGraphRecording()) {
        throw std::logic_error("V2 EP graph requires equal and divisible activation slices");
    }

    // Ragged batches include only nonempty groups, in the same rank order.
    size_t start = 0;
    for (size_t dp = 0; dp < tokens.size(); ++dp) {
        const size_t count = tokens[dp];
        if (!count) {
            continue;
        }
        auto part = packed->narrow({{0, start, count}});
        const int root = static_cast<int>(dp * attention_tp);
        if (rank.tp_rank == root) {
            rt.memcpyD2D(part->data(), local->data(), part->nbytes(), true);
        }
        const auto status = infinicclBcast(part->data(), part->nbytes(), infinicclUInt8, root,
                                           rank.comm, reinterpret_cast<void *>(rt.stream()));
        if (status != infinicclSuccess) {
            throw std::runtime_error("V2 expert input broadcast failed");
        }
        start += count;
    }
    return packed;
}

runtime::Tensor ExpertParallel::sum_len(runtime::Runtime &rt, const runtime::Tensor &partial, runtime::Tensor &residual) const {
    using runtime::Tensor;
    const auto total = std::accumulate(tokens.begin(), tokens.end(), size_t{0});
    if (!total || tokens.size() * attention_tp != static_cast<size_t>(rank.tp_size)
        || static_cast<size_t>(rank.tp_rank) / attention_tp != replica
        || (idle() ? bool(partial) || bool(residual)
                   : !partial || !residual || partial->shape() != residual->shape()
                         || partial->numel() != tokens.at(replica) * hidden_size
                         || partial->dtype() != dtype || residual->dtype() != dtype)) {
        throw std::logic_error("invalid SUM_LEN attention layout");
    }

    // Every rank, including an idle owner, contributes a fresh zeroed buffer.
    // Record the memset and writes: replay must not reuse an old sum. Don't
    // depend on a graph-safe Fill provider for a contiguous zero buffer.
    auto packed = Tensor::empty(rt, {total, hidden_size}, dtype);
    if (rt.isGraphRecording()) {
        using namespace execution::graph;
        rt.addGraphOperator(std::make_shared<RecordedCall>(
            [owner = rt.shared_from_this(), buffer = GraphTensor(rt, packed)]() mutable {
                owner->assertOwnerThread();
                owner->setDeviceMemoryAsync(buffer->data(), 0, buffer->nbytes(), owner->stream());
            },
            true));
    } else {
        rt.setDeviceMemoryAsync(packed->data(), 0, packed->nbytes(), rt.stream());
    }
    if (!idle()) {
        auto dst = local_rows(packed)->view(partial->shape());
        // Attention is partial across TP, but the skip connection is replicated.
        // Contribute it once per owner, never once per lane.
        if (rank.tp_rank % attention_tp == 0) {
            execution::submit<infini::ops::Add>(rt, infini::ops::Add::DefaultConfig(rt.device().type()), partial, residual, dst);
        } else {
            dst->copy_from(rt, partial);
        }
        residual = dst;
    }
    ::infinilm::engine::distributed::allreduce_(rt, packed, packed, infinicclSum, rank.comm);
    return packed;
}

runtime::Tensor ExpertParallel::local_rows(const runtime::Tensor &global) const {
    if (tokens.empty()) {
        return global;
    }
    if (idle()) {
        return {};
    }
    const size_t start = std::accumulate(tokens.begin(), tokens.begin() + replica, size_t{0});
    return global->narrow({{0, start, tokens.at(replica)}});
}

} // namespace infinilm::v2
