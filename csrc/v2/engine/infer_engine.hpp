#pragma once

#include "../../cache/kv_cache.hpp"
#include "../../engine/infer_engine.hpp"
#include "../scheduler/block_allocator.hpp"
#include "../scheduler/schedule_batch.hpp"
#include "../scheduler/scheduler_metrics.hpp"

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

class NativeServingEngine final : public engine::InferEngine {
public:
    struct Event {
        std::string request_id;
        std::int64_t token_id{-1};
        bool finished{false};
        std::string finish_reason;
        std::size_t prompt_tokens{0};
        std::size_t completion_tokens{0};
        double admission_to_first_schedule_ms{-1.0};
    };

    NativeServingEngine(
        const std::string &config_str,
        const engine::distributed::DistConfig &distributed_config,
        runtime::Device::Type device_type,
        const cache::PagedKVCacheConfig *cache_config,
        bool enable_graph_compiling,
        backends::AttentionBackend attention_backend,
        std::optional<runtime::DataType> kv_cache_dtype,
        bool use_mla,
        const std::string &weight_load_mode,
        bool pre_transpose,
        std::size_t max_num_batched_tokens);

    ~NativeServingEngine();

    void start();
    void close();

    void submit(
        std::string request_id,
        std::vector<std::int64_t> prompt_token_ids,
        std::size_t max_new_tokens,
        std::vector<std::int64_t> eos_token_ids,
        bool ignore_eos,
        float temperature,
        float top_p,
        int top_k,
        double server_pre_submit_ms = 0.0);

    bool abort(const std::string &request_id);
    std::vector<Event> poll(std::size_t max_events, std::size_t timeout_ms);
    std::unordered_map<std::string, double> stats() const;

private:
    using Request = RequestState;
    using Batch = ScheduleBatch;
    void scheduler_loop() noexcept;
    Batch get_next_batch_to_run();
    void process_batch_result(
        const Batch &batch,
        const engine::InferEngine::Output &output,
        std::chrono::steady_clock::duration preparation_time,
        std::chrono::steady_clock::duration forward_time,
        std::chrono::steady_clock::duration scheduling_gap);

    bool ensure_blocks_locked(const std::shared_ptr<Request> &request, std::size_t token_count);
    void retire_request_locked(const std::shared_ptr<Request> &request, bool aborted = false);
    void finish_aborted_locked();
    void publish_event_locked(Event event);
    void rethrow_failure_locked() const;

    const std::size_t num_blocks_;
    const std::size_t block_size_;
    const std::size_t max_batch_size_;
    const std::size_t max_num_batched_tokens_;

    mutable std::mutex scheduler_mutex_;
    std::condition_variable scheduler_cv_;
    std::condition_variable event_cv_;
    std::deque<std::shared_ptr<Request>> waiting_queue_;
    std::vector<std::shared_ptr<Request>> running_batch_;
    std::unordered_map<std::string, std::shared_ptr<Request>> requests_;
    BlockAllocator block_allocator_;
    std::deque<Event> events_;
    std::thread scheduler_thread_;
    std::exception_ptr scheduler_failure_;
    bool scheduler_started_{false};
    bool stopping_{false};

    std::chrono::steady_clock::time_point scheduler_start_time_{};
    std::chrono::steady_clock::time_point previous_step_end_{};
    std::chrono::steady_clock::time_point last_log_time_{};
    std::uint64_t forward_steps_{0};
    std::uint64_t prefill_tokens_{0};
    std::uint64_t generated_tokens_{0};
    std::uint64_t last_log_generated_tokens_{0};
    std::size_t decode_steps_since_log_{0};
    SchedulerMetrics timing_metrics_;
};

} // namespace infinilm::v2
