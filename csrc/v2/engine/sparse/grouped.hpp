#pragma once

#include "provider.hpp"

namespace infinilm::v2 {
// One expert per contiguous 256-row tile for DTK's W16A16 assembly kernel.
inline constexpr int grouped_tile = 256;
// Two 128-byte launch descriptors follow the shared FP32 unit scales.
inline constexpr int grouped_meta_floats = 64;
struct GroupedBuffers {
    int *cursor, *row_expert, *inverse;
    void *input, *gate_up, *activated;
    float *ones;
};
struct GroupedProvider {
    int (*histogram)(SparseLayout, const int *ids, int *histogram, void *stream);
    int (*forward)(SparseLayout, int rank, int received, int padded, int intermediate,
                   const int *counts, const int *packets, const void *w13, const void *w2,
                   GroupedBuffers, void *result, void *stream);
};
} // namespace infinilm::v2
