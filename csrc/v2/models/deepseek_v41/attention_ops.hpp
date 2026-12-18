#pragma once

#include "execution/submit.hpp"
#include <base/gated_pair_pool.h>
#include <base/sparse_latent_attention.h>
#include <cmath>

namespace infinilm::v2::deepseek_v41 {

// Metadata, state and scratch belong to the executing rank. The same storage
// must be refreshed in place for a graph replay. Padding slots are negative.
inline void pool_pairs(runtime::Runtime &rt, const runtime::Tensor &values, const runtime::Tensor &gates,
                       const runtime::Tensor &slots, const runtime::Tensor &positions,
                       runtime::Tensor &carry, runtime::Tensor &pooled) {
    using Op = infini::ops::GatedPairPool;
    execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                          values, gates, slots, positions, carry, pooled);
}

inline void sparse_attention(runtime::Runtime &rt, const runtime::Tensor &query, const runtime::Tensor &latents,
                             const runtime::Tensor &indices, const runtime::Tensor &sink, runtime::Tensor &out) {
    using Op = infini::ops::SparseLatentAttention;
    const float scale = 1.f / std::sqrt(static_cast<float>(query->size(2)));
    execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                          query, latents, indices, sink, scale, out);
}
} // namespace infinilm::v2::deepseek_v41
