#pragma once

#include "../scheduler/schedule_batch.hpp"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <unordered_set>

namespace infinilm::v2 {

#if defined(__CUDACC__) || defined(__HIPCC__)
#define V2_WINDOW_HD __host__ __device__
#else
#define V2_WINDOW_HD
#endif

// One descriptor per contiguous request, shared across windowed layers.
// Staging old history separately keeps it readable even when a chunk wraps
// the ring more than once. Only commit the last writer of each physical slot.
struct WindowRun {
    int32_t slot, start, rows, offset, floor;
};

struct WindowLayout {
    int32_t window, capacity, slots, groups, rows;

    void validate() const {
        if (window <= 0 || capacity < window || slots <= 0 || groups < 0 || rows < 0 || int64_t(slots) * capacity > INT32_MAX || int64_t(groups) * window + rows > INT32_MAX) {
            throw std::invalid_argument("invalid V2 window layout or index range");
        }
    }

    V2_WINDOW_HD int32_t zero_row() const { return slots * capacity; }
    V2_WINDOW_HD int32_t write_loc(int32_t row) const { return groups * window + row; }

    V2_WINDOW_HD int32_t history_src(WindowRun r, int32_t j) const {
        const auto pos = r.start - window + j;
        return r.rows && pos >= r.floor ? r.slot * capacity + pos % capacity : zero_row();
    }

    // i is relative to the run. Queries see their own token, then older rows.
    V2_WINDOW_HD int32_t length(WindowRun r, int32_t i) const {
        if (i >= r.rows) {
            return 0;
        }
        const auto visible = r.start + i - r.floor + 1;
        return visible < window ? visible : window;
    }
    V2_WINDOW_HD int32_t index(WindowRun r, int32_t group, int32_t i, int32_t back) const {
        if (back >= length(r, i)) {
            return -1;
        }
        if (back <= i) {
            return write_loc(r.offset + i - back);
        }
        return (group + 1) * window - (back - i);
    }
    V2_WINDOW_HD int32_t commit_loc(WindowRun r, int32_t i) const {
        if (i >= r.rows || r.rows - i > capacity) {
            return -1;
        }
        return r.slot * capacity + (r.start + i) % capacity;
    }

    std::vector<WindowRun> build(const ScheduleBatch &batch, std::size_t slot_group,
                                 const std::vector<int32_t> &floors = {}) const {
        validate();
        auto n = batch.requests.size();
        if (batch.provisional || batch.ends.size() != n || n > std::size_t(groups) || batch.input_token_count > std::size_t(rows) || (!floors.empty() && floors.size() != n)) {
            throw std::invalid_argument("inconsistent V2 request-window batch");
        }
        std::vector<WindowRun> runs(groups);
        std::unordered_set<int32_t> seen;
        std::size_t offset = 0;
        for (std::size_t g = 0; g < n; ++g) {
            const auto &req = *batch.requests[g];
            const auto &table = req.state_tables.at(slot_group);
            const auto start = req.num_computed_tokens;
            const auto end = batch.ends[g];
            const int32_t floor = floors.empty() ? 0 : floors[g];
            if (table.size() != 1 || table[0] < 0 || table[0] >= slots || !seen.insert(table[0]).second || floor < 0 || std::size_t(floor) > start || end <= start || end > INT32_MAX || end - start > batch.input_token_count - offset) {
                throw std::invalid_argument("invalid V2 request-window run");
            }
            runs[g] = {table[0], int32_t(start), int32_t(end - start), int32_t(offset), floor};
            offset += end - start;
        }
        if (offset != batch.input_token_count) {
            throw std::invalid_argument("V2 window token count mismatch");
        }
        return runs;
    }
};
#undef V2_WINDOW_HD
} // namespace infinilm::v2
