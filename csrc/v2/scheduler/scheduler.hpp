#pragma once

#include "cache_manager.hpp"
#include "schedule_batch.hpp"
#include "schedule_policy.hpp"
#include "scheduler_metrics.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace infinilm::v2 {

class Scheduler {
public:
    struct Event {
        std::string request_id;
        std::int64_t token_id{-1};
        bool finished{false};
        std::string finish_reason;
        std::size_t prompt_tokens{0};
        std::size_t completion_tokens{0};
        double admission_to_first_schedule_ms{-1.0};
        std::optional<TokenScore> score{};
    };

    // Some executors gather a rectangular [requests, longest sequence]
    // workspace even though their persistent KV pages are packed.
    struct WorkspaceLimit {
        std::size_t cells;
        std::size_t alignment;
        std::size_t width(std::size_t tokens) const {
            return (1 + (tokens - 1) / alignment) * alignment;
        }
    };
    Scheduler(std::size_t blocks, std::size_t page_size, std::size_t max_batch, std::size_t budget, bool prefix_cache, const std::string &policy, std::size_t chunk_size, const std::vector<StateGroup> &groups = {}, WorkspaceLimit workspace = {0, 1});

    void submit(
        std::string request_id,
        std::vector<std::int64_t> prompt_token_ids,
        std::size_t max_new_tokens,
        std::vector<std::int64_t> eos_token_ids,
        bool ignore_eos,
        float temperature,
        float top_p,
        int top_k,
        double server_pre_submit_ms = 0.0, std::string cache_salt = "", std::optional<int64_t> seed = {}, int top_logprobs = -1, bool sampling_mask = false);

    bool abort(const std::string &request_id);
    std::vector<Event> poll(std::size_t max_events, std::size_t timeout_ms);
    std::unordered_map<std::string, double> stats() const;

private:
    using Request = RequestState;
    using Batch = ScheduleBatch;
    friend class EventLoop;
    friend class NativeServingEngine;
    friend struct SchedulerTestPeer;
    Batch get_next_batch_to_run();
    void process_batch_result(
        const Batch &batch,
        const std::int64_t *token_ids,
        std::chrono::steady_clock::duration preparation_time,
        std::chrono::steady_clock::duration forward_time,
        std::chrono::steady_clock::duration scheduling_gap, bool has_successor = false, const std::vector<TokenScore> &scores = {});

    void retire_request_locked(const std::shared_ptr<Request> &request, bool aborted = false, bool defer_kv_release = false);
    void finish_aborted_locked();
    void publish_event_locked(Event event);
    void rethrow_failure_locked() const;

    std::size_t num_blocks_;
    const std::size_t block_size_;
    const std::size_t max_batch_size_;
    const std::size_t max_prefill_tokens_;

    mutable std::mutex scheduler_mutex_;
    std::condition_variable scheduler_cv_;
    std::condition_variable event_cv_;
    std::deque<std::shared_ptr<Request>> waiting_queue_;
    std::vector<std::shared_ptr<Request>> running_batch_;
    std::unordered_map<std::string, std::shared_ptr<Request>> requests_;
    CacheManager cache_;
    const SchedulePolicy policy_;
    const std::size_t chunk_size_;
    const WorkspaceLimit workspace_;
    std::size_t workspace_peak_cells_{0};
    std::uint64_t workspace_deferrals_{0};
    std::deque<Event> events_;
    std::exception_ptr scheduler_failure_;
    bool scheduler_started_{false};
    bool stopping_{false};

    std::chrono::steady_clock::time_point scheduler_start_time_{};
    std::chrono::steady_clock::time_point previous_step_end_{};
    std::chrono::steady_clock::time_point last_log_time_{};
    std::uint64_t forward_steps_{0};
    std::uint64_t prefill_tokens_{0};
    std::uint64_t generated_tokens_{0};
    std::size_t dp_size_{1};
    std::uint64_t admissions_{0};
    std::uint64_t last_log_generated_tokens_{0};
    std::size_t decode_steps_since_log_{0};
    std::uint64_t preemptions_{0};
    std::uint64_t capacity_deferrals_{0};
    SchedulerMetrics timing_metrics_;
};

} // namespace infinilm::v2
