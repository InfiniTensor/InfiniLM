#pragma once
#include "../../cache/moore_decode.hpp"

#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

#include <cstdint>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infinilm::engine {

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
// Give each warmup request its own physical block. Unused entries are -1.
#else
// One decode token per request, each in a different physical block. Never let
// concurrent warmup requests write the same slot. Unused table entries are -1.
#endif
inline void initialize_paged_prepare_metadata(
    infinilm::runtime::Runtime &runtime,
    infinilm::runtime::Tensor blocks,
    infinilm::runtime::Tensor slots,
    size_t num_blocks,
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    size_t block_size, size_t tokens_per_request = 1) {
#else
    size_t block_size) {
#endif
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording() || !blocks || !slots
        || blocks->device() != runtime.device() || slots->device() != runtime.device()
        || blocks->dtype() != infinilm::runtime::DataType::kInt32
        || slots->dtype() != infinilm::runtime::DataType::kInt64
        || blocks->ndim() != 2 || slots->ndim() != 1
        || !blocks->is_contiguous() || !slots->is_contiguous()
        || blocks->size(0) == 0 || blocks->size(1) == 0
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        || tokens_per_request == 0 || tokens_per_request > block_size
        || slots->size(0) % tokens_per_request != 0
        || slots->size(0) / tokens_per_request != blocks->size(0)
        || blocks->size(0) > num_blocks || num_blocks == 0 || block_size == 0
#else
        || slots->size(0) != blocks->size(0)
        || slots->size(0) > num_blocks || num_blocks == 0 || block_size == 0
#endif
        || num_blocks > static_cast<size_t>(std::numeric_limits<int32_t>::max())
        || block_size > static_cast<size_t>(std::numeric_limits<int64_t>::max()) / num_blocks) {
        throw std::invalid_argument("paged prepare requires disjoint valid block/slot buffers");
    }
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    const auto batch = blocks->size(0);
#else
    const auto batch = slots->size(0);
#endif
    std::vector<int32_t> table(blocks->numel(), -1);
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    std::vector<int64_t> positions(slots->size(0));
#else
    std::vector<int64_t> positions(batch);
#endif
    for (size_t row = 0; row < batch; ++row) {
        table[row * blocks->size(1)] = static_cast<int32_t>(row);
        // The private warmup uses the second slot so the first-append path
        // never clears an existing tile. Replay always uses caller slots.
        if (infinilm::moore::private_paged_cache()) {
            if (block_size != 256 || slots->size(0) != batch) {
                throw std::invalid_argument("Unsupported private cache warmup");
            }
            positions[row] = static_cast<int64_t>(row * block_size + 1);
            continue;
        }
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        for (size_t token = 0; token < tokens_per_request; ++token) {
            positions[row * tokens_per_request + token] = static_cast<int64_t>(row * block_size + token);
        }
#else
        positions[row] = static_cast<int64_t>(row * block_size);
#endif
    }
    runtime.memcpyH2D(blocks->data(), table.data(), table.size() * sizeof(int32_t), false);
    runtime.memcpyH2D(slots->data(), positions.data(), positions.size() * sizeof(int64_t), false);
}

} // namespace infinilm::engine
