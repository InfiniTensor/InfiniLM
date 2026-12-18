#include "dispatch.hpp"
#include "../expert_parallel.hpp"
#include "grouped.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#ifdef __linux__
#include <dlfcn.h>
#endif

namespace infinilm::v2 {
template <class Provider>
static const Provider &load_provider(const char *library, const char *symbol) {
#ifdef __linux__
    // Keep the module resident while previously enqueued kernels can run.
    static const auto *ops = [library, symbol] {
        auto *handle = dlopen(library, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            throw std::runtime_error(dlerror());
        }
        auto init = reinterpret_cast<const Provider *(*)()>(dlsym(handle, symbol));
        if (!init) {
            throw std::runtime_error("invalid Hygon sparse EP provider");
        }
        auto *provider = init();
        if (!provider) {
            throw std::runtime_error("Hygon sparse EP provider failed initialization");
        }
        return provider;
    }();
    return *ops;
#else
    throw std::runtime_error("sparse EP requires the Linux Hygon provider");
#endif
}

const SparseProvider &sparse_provider() {
    return load_provider<SparseProvider>("libinfinilm_v2_sparse_hygon.so", "infinilm_sparse_v1");
}

SparseDispatch::SparseDispatch(::infinilm::engine::RankBarrier *b, infinicclComm_t a, size_t e,
                               size_t topk, size_t h, size_t d, size_t tile, bool grouped_experts)
    : barrier(b), attention(a), runner(e, h, d, tile), experts(e), k(topk), intermediate(d), grouped(nullptr) {
    sparse_provider();
    if (grouped_experts) {
        // Both NT outputs (H and 2*D) use 256-column tiles. This also
        // guarantees the two K dimensions (D and H) are 64-aligned.
        if (!e || !h || !d || d > INT_MAX / 2 || h % grouped_tile || (2 * d) % grouped_tile || e > INT_MAX / std::max(h, 2 * d) || 2 * d > UINT_MAX / h) {
            throw std::invalid_argument("Hygon grouped BF16 needs 256-aligned projection output widths");
        }
        grouped = &load_provider<GroupedProvider>("libinfinilm_v2_grouped_hygon.so", "infinilm_grouped_v1");
    }
}

SparseDispatch::Tensor SparseDispatch::forward(runtime::Runtime &rt, const ExpertParallel &ep, const Tensor &local,
                                               const std::function<std::tuple<Tensor, Tensor>(const Tensor &)> &gate,
                                               const layers::moe::MoeWeights &weights) {
    using Type = runtime::DataType;
    const auto &ops = sparse_provider();
    const size_t world = ep.rank.tp_size, rank = ep.rank.tp_rank, tp = ep.attention_tp;
    const size_t h = ep.hidden_size;
    const size_t n = ep.tokens.at(ep.replica);
    // Replicated attention results: each source row is routed by one TP lane.
    const size_t stride = (n + tp - 1) / tp;
    const size_t start = std::min(n, (rank % tp) * stride);
    const size_t rows = std::min(stride, n - start);
    if (!experts || !k || k > 65535 || !h || h % 2 || h > INT_MAX || world > INT_MAX / (2 * k) || experts > INT_MAX / world || stride > INT_MAX / k / world || (n && (!local || local->size(0) != n || local->size(1) != h || !local->is_contiguous() || local->dtype() != Type::kBFloat16))) {
        throw std::runtime_error("invalid sparse EP layout");
    }
    const SparseLayout shape{int(rows), int(h), int(k), int(experts), int(world)};
    void *stream = reinterpret_cast<void *>(rt.stream());
    Tensor part, ids, scores;
    if (rows) {
        part = local->narrow({{0, start, rows}});
        std::tie(scores, ids) = gate(part);
    }
    auto check = [](int status, const char *what) {
        if (status) {
            throw std::runtime_error(what);
        }
    };
    // Match distributed::submitNow: once a peer operation is posted, an
    // unmatched send cannot safely be drained by a worker exception handler.
    auto exchange = [&](const Tensor &tx, const int *send, Tensor &rx, const int *recv, size_t bytes) {
        barrier->wait();
        if (ops.exchange(tx->data(), send, rx->data(), recv, bytes, world, ep.rank.comm, stream)) {
            std::fprintf(stderr, "V2 sparse EP exchange failed on rank %zu; stopping engine\n", rank);
            std::_Exit(86);
        }
    };
    // Append a histogram only for grouped GEMM. The same count exchange then
    // sizes both the peer packets and each owner's tile-aligned expert rows.
    const size_t header = world * 2 + 1;
    const size_t fields = header + (grouped ? world * experts : 0);
    if (fields > INT_MAX / world) {
        throw std::overflow_error("sparse count table too large");
    }
    auto counts = Tensor::empty(rt, {fields}, Type::kInt32);
    auto all = Tensor::empty(rt, {world, fields}, Type::kInt32);
    auto slots = Tensor::empty(rt, {std::max<size_t>(1, rows * k)}, Type::kInt32);
    auto *positions = reinterpret_cast<int *>(slots->data());
    auto *lengths = reinterpret_cast<int *>(counts->data());
    auto *indices = rows ? reinterpret_cast<int *>(ids->data()) : nullptr;
    check(ops.plan(shape, indices, lengths, positions, stream), "sparse EP planning failed");
    if (grouped) {
        check(grouped->histogram(shape, indices, lengths + header, stream), "expert histogram failed");
    }
    // Agree on counts before any rank posts a point-to-point operation.
    // Only routing counts, maxima and validation status reach the host.
    barrier->wait();
    ::infinilm::engine::distributed::allgather_(rt, all, counts, ep.rank.comm);
    std::vector<int> table(world * fields);
    rt.memcpyD2H(table.data(), all->data(), all->nbytes());
    const int *send = table.data() + rank * fields;
    std::vector<int> recv(world);
    size_t outgoing = 0, incoming = 0, local_k = 0;
    for (size_t peer = 0; peer < world; ++peer) {
        const auto *src = table.data() + peer * fields;
        if (src[2 * world]) {
            throw std::runtime_error("sparse EP router produced invalid expert");
        }
        recv[peer] = src[rank];
        outgoing += send[peer];
        incoming += recv[peer];
        local_k = std::max(local_k, size_t(src[world + rank]));
    }
    if (incoming > INT_MAX / k || outgoing > INT_MAX / k || local_k > k || (incoming && !local_k)) {
        throw std::runtime_error("invalid sparse EP counts");
    }
    // Packet = compacted owner-local expert IDs and weights + BF16 activation.
    // Reserve a non-null pointer even for a rank with no work in one direction.
    const size_t words = h / 2 + 2 * k;
    auto packet = [&](size_t size) { return Tensor::empty(rt, {std::max<size_t>(size, 1), words}, Type::kInt32); };
    auto matrix = [&](size_t size) { return Tensor::empty(rt, {std::max<size_t>(size, 1), h}, ep.dtype); };
    auto tx = packet(outgoing), rx = packet(incoming);
    if (rows) {
        check(ops.pack(shape, part->data(), indices, reinterpret_cast<float *>(scores->data()), lengths, positions, tx->data(), stream), "sparse EP pack failed");
    }
    exchange(tx, send, rx, recv.data(), words * sizeof(int));

    Tensor result;
    if (incoming && grouped) {
        size_t padded = 0;
        for (size_t i = 0; i < experts; ++i) {
            size_t routes = 0;
            for (size_t peer = 0; peer < world; ++peer) {
                routes += table[peer * fields + header + rank * experts + i];
            }
            padded += (routes + grouped_tile - 1) / grouped_tile * grouped_tile;
        }
        if (!padded || padded > UINT_MAX / std::max(h, 2 * intermediate)) {
            throw std::overflow_error("invalid grouped MoE row count");
        }
        auto cursor = Tensor::empty(rt, {experts}, Type::kInt32);
        auto labels = Tensor::empty(rt, {padded}, Type::kInt32);
        auto inverse = Tensor::empty(rt, {incoming, k}, Type::kInt32);
        auto x = matrix(padded);
        auto up = Tensor::empty(rt, {padded, 2 * intermediate}, ep.dtype);
        auto act = Tensor::empty(rt, {padded, intermediate}, ep.dtype);
        auto ones = Tensor::empty(rt, {std::max(padded, experts * std::max(h, 2 * intermediate)) + grouped_meta_floats}, Type::kFloat32);
        GroupedBuffers buffers{reinterpret_cast<int *>(cursor->data()), reinterpret_cast<int *>(labels->data()),
                               reinterpret_cast<int *>(inverse->data()), x->data(), up->data(), act->data(),
                               reinterpret_cast<float *>(ones->data())};
        result = matrix(incoming);
        check(grouped->forward(shape, int(rank), int(incoming), int(padded), int(intermediate),
                               reinterpret_cast<const int *>(all->data()), reinterpret_cast<const int *>(rx->data()),
                               weights.packed_w13->data(), weights.packed_w2->data(), buffers, result->data(), stream),
              "Hygon grouped BF16 expert execution failed");
    } else if (incoming) {
        auto x = matrix(incoming);
        auto local_ids = Tensor::empty(rt, {incoming, local_k}, Type::kInt32);
        auto local_scores = Tensor::empty(rt, {incoming, local_k}, Type::kFloat32);
        check(ops.unpack(shape, int(incoming), int(local_k), rx->data(), x->data(), reinterpret_cast<int *>(local_ids->data()), reinterpret_cast<float *>(local_scores->data()), stream), "sparse EP unpack failed");
        layers::moe::DispatchOutput input{layers::moe::DispatchOutputFormat::Standard, x, {}, {local_scores, local_ids, {}}, {}};
        result = runner.run(rt, input, weights, workspace).hidden_states;
    } else {
        result = matrix(0);
    }
    auto returned = matrix(outgoing);
    exchange(result, recv.data(), returned, send, h * 2);
    Tensor shard, full;
    if (n) {
        shard = matrix(stride);
        check(ops.combine(shape, int(stride), positions, returned->data(), shard->data(), stream), "sparse EP combine failed");
        if (tp > 1) {
            full = matrix(tp * stride);
        }
    }
    barrier->wait();
    if (!n || tp == 1) {
        return shard;
    }
    ::infinilm::engine::distributed::allgather_(rt, full, shard, attention);
    return full->narrow({{0, 0, n}});
}
} // namespace infinilm::v2
