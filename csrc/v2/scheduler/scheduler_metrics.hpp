#pragma once

#include <algorithm>
#include <cstdint>

namespace infinilm::v2 {

struct TimingSummary {
    std::uint64_t count{0};
    double sum_ms{0.0};
    double max_ms{0.0};

    void record(double milliseconds) {
        ++count;
        sum_ms += milliseconds;
        max_ms = std::max(max_ms, milliseconds);
    }

    double mean_ms() const { return count == 0 ? 0.0 : sum_ms / static_cast<double>(count); }
};

struct SchedulerMetrics {
    std::uint64_t graph_decode_steps{}, graph_extend_steps{};
    std::uint64_t piecewise_prefill_steps{}, piecewise_mixed_steps{};
    std::uint64_t padded_prefill_steps{}, padded_mixed_steps{};
    TimingSummary admission_to_schedule;
    TimingSummary schedule_round;
    TimingSummary input_build;
    std::uint64_t decode_tokens{}, ahead_tokens{}, discarded_ahead_tokens{}, ticket_rounds{}, table_hits{}, upload_bytes{};
    // Rejection reasons are per round and not mutually exclusive.
    std::uint64_t prefill{}, queued{}, incomplete{}, terminal{}, length{}, page{}, stopping{};
};

} // namespace infinilm::v2
