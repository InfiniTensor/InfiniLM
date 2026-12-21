#pragma once

#include "../../engine/window_layout.hpp"
#include "state_plan.hpp"

namespace infinilm::v2::deepseek_v41 {

// Snapshot once per scheduled batch, not once per layer. Neither a rank nor
// a graph replay may follow mutable request tables after the step retires.
struct ScheduledState {
    std::vector<WindowRun> windows;
    std::vector<int32_t> slots, positions, full_writes, pair_writes;
    std::vector<int32_t> requests, full_lengths, pair_lengths;
    std::vector<int64_t> full_rope, pair_rope;

    // A single request may finish a pair from the preceding chunk and leave
    // the next pair unfinished. Only the latter lives in the slot's carry.
    void prepare(const ScheduleBatch &batch, const WindowLayout &layout,
                 size_t full_page_rows, size_t pair_page_rows) {
        if (!full_page_rows || !pair_page_rows) {
            throw std::invalid_argument("DeepSeek V4.1 requires both page sizes");
        }
        windows = layout.build(batch, StatePlan::slot_group);
        slots.assign(layout.rows, -1);
        positions.assign(layout.rows, -1);
        full_writes.assign(layout.rows, -1);
        pair_writes.assign(layout.rows, -1);
        requests.assign(layout.rows, -1);
        full_lengths.assign(layout.rows, 0);
        pair_lengths.assign(layout.rows, 0);
        full_rope.assign(layout.rows, 0);
        pair_rope.assign(layout.rows, 0);
        for (size_t i = 0; i < batch.requests.size(); ++i) {
            const auto &req = *batch.requests[i];
            const auto &run = windows[i];
            for (int32_t j = 0; j < run.rows; ++j) {
                const auto t = run.offset + j;
                const auto pos = run.start + j;
                slots[t] = run.slot;
                positions[t] = pos;
                requests[t] = int32_t(i);
                full_lengths[t] = pos + 1;
                pair_lengths[t] = (pos + 1) / 2;
                full_rope[t] = pos;
                pair_rope[t] = pos - pos % 2;
                full_writes[t] = StatePlan::global_row(req, 1, pos, full_page_rows);
                pair_writes[t] = StatePlan::global_row(req, 2, pos, pair_page_rows);
            }
        }
    }
};
} // namespace infinilm::v2::deepseek_v41
