#pragma once

#include "../../runtime/runtime.hpp"
#include "../../runtime/tensor.hpp"
#include "../../runtime/utils.hpp"
#include <infini/rt/device_guard.h>

#include <array>
#include <cstring>
#include <optional>
#include <vector>

namespace infinilm::v2 {
// Single producer (rank worker), single consumer (scheduler). The worker handoff
// publishes the event; the scheduler drains it before recycling this slot.
struct ExecutionTicket {
    using Tensor = runtime::Tensor;
    using Fields = std::array<const std::optional<Tensor> *, 8>;
    std::vector<size_t> source_rows;
    std::shared_ptr<runtime::Memory> host, result;
    infini::rt::runtime::Event event{};
    runtime::Device device{runtime::Device::Type::kCpu};
    bool pending{};

    ~ExecutionTicket() noexcept {
        if (!event) {
            return;
        }
        try {
            wait();
            infini::rt::DeviceGuard guard(device.type(), device.index(), true);
            INFINILM_CHECK_ERROR(infini::rt::runtime::EventDestroy(event));
        } catch (...) { std::terminate(); }
    }

    void wait() {
        if (!pending) {
            return;
        }
        infini::rt::DeviceGuard guard(device.type(), device.index(), true);
        INFINILM_CHECK_ERROR(infini::rt::runtime::EventSynchronize(event));
        pending = false;
    }

    std::array<Tensor, 8> stage(runtime::Runtime &rt, const Fields &fields, const Tensor &previous) {
        if (pending) {
            throw std::logic_error("reused a pending V2 ticket");
        }
        device = rt.device();
        if (!event) {
            INFINILM_CHECK_ERROR(infini::rt::runtime::EventCreate(&event));
        }
        const auto rows = source_rows.size();
        auto ids = fields[0]->value();
        if (rows > ids->numel() || (rows && !previous)) {
            throw std::logic_error("invalid token relay");
        }
        for (auto i : source_rows) {
            if (i >= previous->numel()) {
                throw std::logic_error("stale token row");
            }
        }
        std::array<size_t, 8> offsets{};
        std::size_t bytes = 0;
        // Compute the metadata offsets relative to the end of the ID array.
        for (size_t i = 1; i < fields.size(); ++i) {
            bytes = (bytes + 7) & ~size_t{7};
            offsets[i] = bytes;
            bytes += fields[i]->value()->nbytes();
        }
        bytes = (bytes + 7) & ~size_t{7};
        // Layout: decode IDs | prompt IDs | alignment | metadata.
        const auto id_bytes = ids->nbytes();
        const auto total = bytes + id_bytes;
        const auto skip = rows * sizeof(int64_t);
        if (!host || host->size() < total) {
            host = rt.allocatePinnedHostMemory(total);
        }
        auto gpu = rt.allocateMemory(total);
        std::array<Tensor, 8> views;
        for (size_t i = 0; i < fields.size(); ++i) {
            const auto &src = fields[i]->value();
            const auto offset = i ? id_bytes + offsets[i] : 0;
            const auto prefix = i ? 0 : skip;
            std::memcpy(host->data() + offset + prefix, src->data() + prefix, src->nbytes() - prefix);
            views[i] = Tensor::from_blob(gpu->data() + offset, src->shape(), src->dtype(), rt.device(), gpu);
        }
        rt.memcpyH2D(gpu->data() + skip, host->data() + skip, total - skip, true);
        for (size_t i = 0; i < rows;) {
            size_t j = i + 1;
            while (j < rows && source_rows[j] == source_rows[i] + j - i) {
                ++j;
            }
            rt.memcpyD2D(gpu->data() + i * sizeof(int64_t), previous->data() + source_rows[i] * sizeof(int64_t), (j - i) * sizeof(int64_t), true);
            i = j;
        }
        return views;
    }

    Tensor publish(runtime::Runtime &rt, const Tensor &ids) {
        if (!result || result->size() < ids->nbytes()) {
            result = rt.allocatePinnedHostMemory(ids->nbytes());
        }
        auto view = Tensor::from_blob(result->data(), ids->shape(), ids->dtype(), result->device(), result);
        INFINILM_CHECK_ERROR(infini::rt::runtime::MemcpyAsync(result->data(), ids->data(), ids->nbytes(), infini::rt::runtime::kMemcpyDeviceToHost, rt.stream()));
        INFINILM_CHECK_ERROR(infini::rt::runtime::EventRecord(event, rt.stream()));
        pending = true;
        return view;
    }
};
} // namespace infinilm::v2
