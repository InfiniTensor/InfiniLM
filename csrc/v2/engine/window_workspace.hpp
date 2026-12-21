#pragma once
#include "execution/submit.hpp"
#include "window_layout.hpp"
#include <base/ring_exchange.h>
#include <base/rolling_window_map.h>

namespace infinilm::v2 {

// Per execution bucket, shared by layers with the same window layout. Only
// the descriptor changes on replay. Layer rings must outlive this workspace.
class WindowWorkspace {
public:
    WindowWorkspace(runtime::Runtime &rt, WindowLayout layout, size_t width, size_t extra_rows = 0)
        : layout_(layout) {
        layout_.validate();
        if (!layout.groups || !layout.rows || !width || width > INT32_MAX) {
            throw std::invalid_argument("V2 window workspace needs positive bucket dimensions");
        }
        static_assert(sizeof(WindowRun) == 5 * sizeof(int32_t));
        const size_t rows = layout.rows, groups = layout.groups, window = layout.window;
        auto ints = [&](runtime::Shape shape) {
            return runtime::Tensor::empty(rt, shape, runtime::DataType::kInt32);
        };
        runs_ = ints({groups, 5});
        indices_ = ints({rows, 1, window});
        history_ = ints({groups * window});
        commits_ = ints({rows});
        slots_ = ints({rows});
        positions_ = ints({rows});
        // Reserve an optional tail for gathered sparse rows, so the attention
        // kernel can read both banks without copying the local window.
        const auto local = groups * window + rows;
        if (extra_rows > INT32_MAX - local) {
            throw std::invalid_argument("window and sparse rows exceed int32 indexing");
        }
        bank_ = runtime::Tensor::empty(rt, {local + extra_rows, 1, width}, runtime::DataType::kBFloat16);
        staged_ = bank_->narrow({{0, 0, local}});
        current_ = staged_->narrow({{0, groups * window, rows}});
    }

    // Bind a validated WindowLayout::build result through the batch uploader.
    runtime::Tensor &descriptors() { return runs_; }
    const runtime::Tensor &slots() const { return slots_; }
    const runtime::Tensor &positions() const { return positions_; }
    const runtime::Tensor &indices() const { return indices_; }
    runtime::Tensor &current() { return current_; }
    const runtime::Tensor &bank() const { return bank_; }
    size_t local_rows() const { return staged_->size(0); }

    void prepare(runtime::Runtime &rt) {
        using Op = infini::ops::RollingWindowMap;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()),
                              runs_, int64_t(layout_.capacity), indices_, history_, commits_, slots_, positions_);
    }

    // Write the layer's projected KVs to current() first. Consume the returned
    // staged table on this stream before projecting the following layer.
    const runtime::Tensor &stage(runtime::Runtime &rt, runtime::Tensor &ring) {
        if (ring->ndim() != 3 || ring->size(0) != size_t(layout_.capacity) * layout_.slots) {
            throw std::invalid_argument("V2 ring capacity does not match window bucket");
        }
        using Op = infini::ops::RingExchange;
        execution::submit<Op>(rt, execution::RecordingPolicy::DeviceOnly, Op::DefaultConfig(rt.device().type()), history_, commits_, ring, staged_);
        return staged_;
    }

private:
    WindowLayout layout_;
    runtime::Tensor runs_, indices_, history_, commits_, slots_, positions_, bank_, staged_, current_;
};
} // namespace infinilm::v2
