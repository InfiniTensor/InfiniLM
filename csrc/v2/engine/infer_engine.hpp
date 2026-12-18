#pragma once

#include "../../cache/kv_cache.hpp"
#include "../scheduler/event_loop.hpp"
#include "../scheduler/schedule_batch.hpp"
#include "../scheduler/scheduler_metrics.hpp"
#include "model_engine.hpp"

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
    using Event = Scheduler::Event;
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
        std::size_t max_num_batched_tokens, bool prefix_cache, const std::string &policy, std::size_t chunk_size,
        GraphCaptureOptions graphs = {}, size_t dp_size = 1, bool grouped_experts = false, const engine::NodeConfig &nodes = {});

    ~NativeServingEngine();

    void start();
    void close();
    uint64_t active_cluster_step() { return loop_.steps() ? loop_.steps()->active_step() : 0; }
    bool cluster_stopped() { return loop_.steps() && loop_.steps()->stopped(); }
    void configure_kv_budget(double fraction, size_t max_pages);
    size_t kv_pages() const;

    void submit(
        std::string request_id,
        std::vector<std::int64_t> prompt_token_ids,
        std::size_t max_new_tokens,
        std::vector<std::int64_t> eos_token_ids,
        bool ignore_eos,
        float temperature,
        float top_p,
        int top_k,
        double server_pre_submit_ms = 0.0, std::string cache_salt = "");

    bool abort(const std::string &request_id);
    std::vector<Event> poll(std::size_t max_events, std::size_t timeout_ms);
    std::unordered_map<std::string, double> stats() const;

private:
    void finalize_cache_before_compile() override;
    double static_fraction_{};
    size_t max_pages_{};
    std::vector<int64_t> forward_replicas(const ScheduleBatch &batch);
    std::vector<std::shared_ptr<ExecutionTicket>> replica_tickets_;
    Scheduler scheduler_;
    EventLoop loop_;
};

} // namespace infinilm::v2
