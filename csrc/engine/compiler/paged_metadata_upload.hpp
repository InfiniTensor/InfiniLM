#pragma once

#include "runtime/runtime.hpp"
#include "runtime/tensor.hpp"

#include <array>
#include <cstring>
#include <exception>
#include <memory>

namespace infinilm::engine {

// One worker-owned, bounded pinned buffer for a compiled decode plan. Uploads
// complete before return: callers may immediately release/reuse CPU inputs.
// No model arithmetic or captured tensor addresses change.
class PagedMetadataUpload {
public:
    using Tensors = std::array<runtime::Tensor, 7>;

    bool try_upload(runtime::Runtime &runtime, Tensors dst,
                    const Tensors &src, size_t table_columns) {
        runtime.assertOwnerThread();
        if (runtime.device().type() != runtime::Device::Type::kHygon
            || runtime.graphCaptureState()
                   != execution::graph::GraphManager::CaptureState::kInactive) {
            return false;
        }
        if (staging_ && staging_->allocation_owner().get() != &runtime) {
            return false;
        }
        constexpr size_t kLimit = 1U << 20;
        std::array<size_t, 7> offsets{};
        size_t total = 0;
        for (size_t i = 0; i < dst.size(); ++i) {
            if (!dst[i] || !src[i] || dst[i]->device() != runtime.device()
                || src[i]->device().type() != runtime::Device::Type::kCpu
                || !dst[i]->is_contiguous() || !src[i]->is_contiguous()
                || dst[i]->dtype() != src[i]->dtype()
                || (dst[i]->dtype() != runtime::DataType::kInt32
                    && dst[i]->dtype() != runtime::DataType::kInt64)
                || (i < 6 && dst[i]->shape() != src[i]->shape())) {
                return false;
            }
            auto owner = dst[i]->allocation_owner();
            if (owner && owner.get() != &runtime) {
                return false;
            }
            const size_t bytes = dst[i]->nbytes();
            if (bytes == 0 || bytes > kLimit || total > kLimit - bytes) {
                return false;
            }
            offsets[i] = total;
            total = (total + bytes + 63) & ~size_t{63};
        }
        const auto &table = dst.back();
        const auto &source_table = src.back();
        if (table->dtype() != runtime::DataType::kInt32
            || table->ndim() != 2 || source_table->ndim() != 2
            || table->size(0) != source_table->size(0)
            || table_columns == 0 || table_columns > table->size(1)
            || table_columns > source_table->size(1)) {
            return false;
        }
        // Validate all inputs before allocating, filling or submitting anything.
        if (!staging_ || staging_->size() < total) {
            staging_ = runtime.allocatePinnedHostMemory(total);
        }
        for (size_t i = 0; i < 6; ++i) {
            std::memcpy(staging_->data() + offsets[i], src[i]->data(), dst[i]->nbytes());
        }
        auto *packed_table = staging_->data() + offsets.back();
        std::memset(packed_table, 0xFF, table->nbytes());
        for (size_t row = 0; row < table->size(0); ++row) {
            std::memcpy(packed_table + row * table->size(1) * sizeof(int32_t),
                        source_table->data() + row * source_table->size(1) * sizeof(int32_t),
                        table_columns * sizeof(int32_t));
        }
        try {
            for (size_t i = 0; i < dst.size(); ++i) {
                runtime.memcpyH2D(dst[i]->data(), staging_->data() + offsets[i],
                                  dst[i]->nbytes(), true);
            }
            runtime.syncStream();
        } catch (...) {
            // Pinned source and destination storage must outlive pending DMA,
            // including an exception after only some uploads were submitted.
            try {
                runtime.syncStream();
            } catch (...) {
                std::terminate();
            }
            throw;
        }
        return true;
    }

private:
    std::shared_ptr<runtime::Memory> staging_;
};

} // namespace infinilm::engine
