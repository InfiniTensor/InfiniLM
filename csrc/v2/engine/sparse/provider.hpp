#pragma once
#include <cstddef>

// Keep HIP and RCCL headers out of the portable V2 target. These entry points
// enqueue work on the calling rank's stream, never on a default stream.
namespace infinilm::v2 {
struct SparseLayout {
    int rows, width, topk, local_experts, world;
};
struct SparseProvider {
    int (*plan)(SparseLayout, const int *ids, int *counts, int *slots, void *stream);
    int (*pack)(SparseLayout, const void *x, const int *ids, const float *scores, const int *counts, int *slots, void *out, void *stream);
    int (*exchange)(const void *send, const int *send_counts, void *recv, const int *recv_counts,
                    size_t row_bytes, int world, void *comm, void *stream);
    int (*unpack)(SparseLayout, int received, int k, const void *pack, void *x, int *ids, float *weights, void *stream);
    int (*combine)(SparseLayout, int padded, const int *slots, const void *returns, void *out, void *stream);
};
const SparseProvider &sparse_provider();
} // namespace infinilm::v2
