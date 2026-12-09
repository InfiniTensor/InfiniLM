#pragma once
#include "runtime/runtime.hpp"
#include <memory>

namespace infinilm::v2 {
// One instance per rank thread. Preparation sees the immutable CPU scheduler
// snapshot; all layers and captured launches see only the prepared device slot.
class DeviceResourceCache {
public:
    DeviceResourceCache();
    ~DeviceResourceCache();
    DeviceResourceCache(const DeviceResourceCache &) = delete;
    static DeviceResourceCache &current();
    bool enabled() const;
    void reset();
    void select(runtime::Runtime &, const runtime::Tensor &lengths, const runtime::Tensor &table,
                size_t tokens, size_t page, size_t physical_pages, size_t graph_width = 0);
    bool decode(runtime::Runtime &, const runtime::Tensor &q, const runtime::Tensor &k,
                const runtime::Tensor &v, const runtime::Tensor &out, float scale);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
} // namespace infinilm::v2
