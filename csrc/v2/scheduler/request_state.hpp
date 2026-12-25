#pragma once
#include "../sampling/types.hpp"

#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace infinilm::v2 {

struct RequestState {
    enum class Status { kWaiting,
                        kRunning,
                        kFinished,
                        kAborted };

    std::string request_id;
    std::string cache_salt;
    std::vector<std::int64_t> prompt_token_ids;
    std::vector<std::int64_t> generated_token_ids;
    std::vector<std::int64_t> eos_token_ids;
    std::vector<std::int32_t> block_table;
    // Optional per-group IDs, indexed by the model's state plan.
    std::vector<std::vector<std::int32_t>> state_tables;
    // A reused external request ID or a replay after KV retraction must never
    // hit the compact page-table snapshot of the previous allocation.
    std::uint64_t admission_id{};
    std::size_t replica{};
    std::uint64_t kv_epoch{};
    std::size_t num_computed_tokens{0};
    std::size_t num_committed_tokens{0};
    std::size_t max_new_tokens{0};
    uint64_t sampling_seed{};
    int top_logprobs{-1};
    bool sampling_mask{};
    SamplingRow sampling_row(size_t end) const {
        auto position = end > prompt_token_ids.size() ? end - prompt_token_ids.size() : 0;
        return {temperature, top_p, top_k, sampling_uniform(sampling_seed, position), top_logprobs, sampling_mask};
    }

    float temperature{0.0f};
    float top_p{1.0f};
    int top_k{1};
    bool ignore_eos{false};
    Status status{Status::kWaiting};
    std::atomic<bool> aborted{false};
    std::chrono::steady_clock::time_point admitted_at{};
    std::chrono::steady_clock::time_point first_scheduled_at{};
    double server_pre_submit_ms{0.0};
    bool first_schedule_reported{false};

    std::size_t total_length() const {
        return prompt_token_ids.size() + generated_token_ids.size();
    }

    bool is_terminal() const {
        return status == Status::kFinished || status == Status::kAborted;
    }
};

} // namespace infinilm::v2
