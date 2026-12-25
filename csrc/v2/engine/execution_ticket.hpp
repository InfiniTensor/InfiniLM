#pragma once

#include "../../runtime/runtime.hpp"
#include "../../runtime/tensor.hpp"
#include "../../runtime/utils.hpp"
#include "../sampling/score_buffer.hpp"
#include <infini/rt/device_guard.h>

#include <array>
#include <cstring>
#include <optional>
#include <vector>

namespace infinilm::v2 {
// Single producer (rank worker), single consumer (scheduler). The worker handoff
// publishes the event; the scheduler drains it before recycling this slot.
struct RankTicket {
    using Tensor = runtime::Tensor;
    using Fields = std::array<const std::optional<Tensor> *, 10>;
    using Views = std::array<Tensor, 10>;
    std::shared_ptr<runtime::Memory> host, result, gpu;
    sampling::ScoreBuffer score_buffer;
    Tensor resident_table;
    runtime::Shape resident_shape;
    size_t table_offset{}, upload_bytes{};
    bool reused_table{};
    bool full_graph{};
    bool piecewise_graph{};
    bool padded_prefill_graph{};
    infini::rt::runtime::Event event{};
    runtime::Device device{runtime::Device::Type::kCpu};
    bool pending{};

    ~RankTicket() noexcept {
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

    void prepare_event(runtime::Runtime &rt) {
        if (pending) {
            throw std::logic_error("reused a pending V2 ticket");
        }
        device = rt.device();
        if (!event) {
            INFINILM_CHECK_ERROR(infini::rt::runtime::EventCreate(&event));
        }
    }

    Views stage(runtime::Runtime &rt, const Fields &fields, const Tensor &previous,
                const std::vector<size_t> &source_rows, const Tensor &source_table,
                const std::shared_ptr<runtime::Memory> &fixed_gpu = {}, size_t fixed_width = 0,
                size_t piecewise_rows = 0) {
        prepare_event(rt);
        padded_prefill_graph = false;
        piecewise_graph = fixed_gpu && piecewise_rows;
        full_graph = fixed_gpu && !piecewise_graph;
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
        std::array<size_t, 10> offsets{};
        std::size_t bytes = 0;
        // Compute the metadata offsets relative to the end of the ID array.
        // Keep the page table last so a hit still needs only one H2D.
        constexpr size_t table = 6;
        // Slot mapping is consumed by captured KV writes. Put it before
        // variable-length row metadata so its address depends only on tokens.
        const bool recurrent = fields[8] && fields[8]->has_value();
        if (recurrent != (fields[9] && fields[9]->has_value())) {
            throw std::logic_error("recurrent state needs both read and write indices");
        }
        const std::array<int, 9> order = piecewise_rows ? std::array<int, 9>{1, 7, 2, 3, 4, 5, 8, 9, 6} : std::array<int, 9>{1, 2, 3, 4, 5, 7, 8, 9, 6};
        for (auto i : order) {
            if (i >= 8 && !recurrent) {
                continue;
            }
            bytes = (bytes + 7) & ~size_t{7};
            offsets[i] = bytes;
            bytes += i == table && fixed_width ? fields[i]->value()->size(0) * fixed_width * sizeof(int32_t) : fields[i]->value()->nbytes();
        }
        bytes = (bytes + 7) & ~size_t{7};
        // Layout: decode IDs | prompt IDs | alignment | metadata.
        const auto id_bytes = ids->nbytes();
        const auto total = bytes + id_bytes;
        const auto skip = rows * sizeof(int64_t);
        if (!host || host->size() < total) {
            host = rt.allocatePinnedHostMemory(total);
        }
        if (fixed_gpu && fixed_gpu->size() < total) {
            throw std::logic_error("graph input arena too small");
        }
        // One stable allocation and one packed upload. Only copy the live
        // rows; reserve metadata space for the other rows at capture time.
        const auto reserve = !fixed_gpu && piecewise_rows ? total + piecewise_rows * (fixed_width + 4) * sizeof(int32_t) + 32 : total;
        if (!fixed_gpu && (!gpu || gpu->size() < reserve)) {
            gpu = rt.allocateMemory(reserve);
            resident_table.reset();
        }
        const auto new_offset = id_bytes + offsets[table];
        const auto &src_table = fields[table]->value();
        // The finite paged decode path may repack the same snapshot into a
        // fresh, padded host table. Its effective width is part of the key.
        const auto &destination = fixed_gpu ? fixed_gpu : gpu;
        reused_table = !fixed_gpu && resident_table && resident_table->data() == source_table->data()
                    && resident_shape == src_table->shape() && table_offset == new_offset;
        Views views{};
        for (size_t i = 0; i < (recurrent ? fields.size() : 8); ++i) {
            const auto &src = fields[i]->value();
            const auto offset = i ? id_bytes + offsets[i] : 0;
            const auto prefix = i ? 0 : skip;
            auto shape = src->shape();
            if (i == table && fixed_width && src->size(1) != fixed_width) {
                if (src->size(1) > fixed_width || src->dtype() != runtime::DataType::kInt32 || !src->is_contiguous()) {
                    throw std::logic_error("incompatible graph page table");
                }
                auto *dst = host->data() + offset;
                const auto stride = fixed_width * sizeof(int32_t);
                const auto live = src->size(1) * sizeof(int32_t);
                for (size_t row = 0; row < shape[0]; ++row) {
                    std::memcpy(dst + row * stride, src->data() + row * live, live);
                    std::memset(dst + row * stride + live, 0xff, stride - live);
                }
                shape[1] = fixed_width;
            } else if (i != table || !reused_table) {
                std::memcpy(host->data() + offset + prefix, src->data() + prefix, src->nbytes() - prefix);
            }
            views[i] = Tensor::from_blob(destination->data() + offset, shape, src->dtype(), rt.device(), destination);
        }
        upload_bytes = (reused_table ? new_offset : total) - skip;
        rt.memcpyH2D(destination->data() + skip, host->data() + skip, upload_bytes, true);
        resident_table = fixed_gpu ? Tensor{} : source_table;
        resident_shape = src_table->shape();
        table_offset = new_offset;
        for (size_t i = 0; i < rows;) {
            size_t j = i + 1;
            while (j < rows && source_rows[j] == source_rows[i] + j - i) {
                ++j;
            }
            rt.memcpyD2D(destination->data() + i * sizeof(int64_t), previous->data() + source_rows[i] * sizeof(int64_t), (j - i) * sizeof(int64_t), true);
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
        record(rt);
        return view;
    }

    void record(runtime::Runtime &rt) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::EventRecord(event, rt.stream()));
        pending = true;
    }
};

// Only the batch plan is shared. Never share pinned scratch, a resident page
// table or an event between device workers, even when their row layouts match.
struct ExecutionTicket {
    explicit ExecutionTicket(size_t tp_size) : ranks(tp_size) {}
    std::vector<RankTicket> ranks;
    runtime::Tensor source_table;
    std::vector<size_t> source_rows;

    void wait() {
        for (auto &rank : ranks) {
            rank.wait();
        }
    }
};
} // namespace infinilm::v2
