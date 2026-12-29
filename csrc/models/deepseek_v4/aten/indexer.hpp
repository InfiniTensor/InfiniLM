#pragma once

#include "compression.hpp"

namespace infinilm::models::deepseek_v4 {

struct ChunkRotary;
struct IndexerCache {
    CompressionCache compressed;
    at::Tensor freq;
};

// Returns a causal [current tokens, completed four-token blocks] mask.
at::Tensor index_mask(const Context &ctx, const at::Tensor &x, const at::Tensor &qa,
                      int layer, IndexerCache &cache, int64_t past);
at::Tensor index_mask(const Context &ctx, const at::Tensor &x, const at::Tensor &qa,
                      int layer, IndexerCache &cache, const ChunkRotary &chunk);

} // namespace infinilm::models::deepseek_v4
