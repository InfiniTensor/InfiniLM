#pragma once

#include "compression.hpp"
#include "indexer.hpp"

namespace infinilm::models::deepseek_v4 {

// Owned by one decode call. All layers see the same token positions,
// but only compressed layers use YaRN. Never carry phases across chunks.
struct ChunkRotary {
    struct Phases {
        at::Tensor freq, forward, inverse;
    };
    explicit ChunkRotary(int64_t past) : past(past) {}
    const int64_t past;
    at::Tensor positions;
    Phases plain, compressed;
};

struct LayerCache {
    int64_t length = 0;
    at::Tensor window;
    at::Tensor freq;
    CompressionCache compressor;
    IndexerCache indexer;
};

struct Context;
at::Tensor attention(const Context &ctx, const at::Tensor &x, int layer, LayerCache &cache, ChunkRotary &chunk);

} // namespace infinilm::models::deepseek_v4
