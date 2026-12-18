#pragma once
#include "../../weights/weights.hpp"

#include "../../config/model_config.hpp"
#include "../../global_state/global_state.hpp"
#include "../../models/infinilm_model.hpp"
#include "engine/distributed/distributed.hpp"
#include "engine/rank_barrier.hpp"
#include "execution_ring.hpp"
#include "rank_worker.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <optional>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace infinilm::v2::engine {

// Owns all local worker lifetimes, device groups and model state.
class ThreadRankGroup final : public RankGroup {
public:
    using Input = RankWorker::Input;

    using Output = RankWorker::Output;

    ThreadRankGroup(
        std::shared_ptr<config::ModelConfig> model_config,
        const distributed::DistConfig &distributed_config,
        infinilm::runtime::Device::Type device_type,
        const cache::CacheConfig *cache_config = nullptr,
        bool enable_graph_compiling = false,
        backends::AttentionBackend attention_backend = backends::AttentionBackend::Default,
        std::optional<infinilm::runtime::DataType> kv_cache_dtype = std::nullopt,
        bool use_mla = false,
        const std::string &weight_load_mode = "async",
        bool pre_transpose = false, GraphCaptureOptions graphs = {}, size_t dp_size = 1, bool grouped_experts = false, const NodeConfig &nodes = {});

    // Load a parameter to all workers (each can extract its shard inside RankWorker)
    void load_param(const std::string &name, const infinilm::runtime::Tensor &param);

    // Load a batch of parameters to all workers, syncing each worker once after the batch.
    void load_params(const std::unordered_map<std::string, infinilm::runtime::Tensor> &params, bool strict = true);

    // process the weights after loading on all workers (e.g., for quantization)
    void process_weights_after_loading();

    // return the parameters (i.e. weights and biases).
    std::vector<std::unordered_map<std::string, infinilm::weights::Weight>> state_dict();

    std::vector<std::string> state_dict_keys();

    Submission submit(StepPlan plan) override;
    std::vector<int64_t> collect(ExecutionHandle handle) override;

    void compile();

    void reset_cache(const cache::CacheConfig *new_config);

    std::vector<std::vector<infinilm::runtime::Tensor>> get_kv_cache();
    // Readonly real VideoNSA raw-pool lifetime; never a tensor pointer.
    std::uint64_t get_nsa_pool_epoch();

    ~ThreadRankGroup();

    const distributed::DistConfig &get_dist_config() const;

    // Get current KV configuration
    std::unique_ptr<cache::CacheConfig> get_cache_config() const;

    void configure_kv_budget(double fraction, size_t max_pages);
    void check_start() const;

    size_t replica_count() const { return attention_groups_.size(); }
    size_t decode_bucket(size_t rows) const { return workers_.front()->decode_bucket(rows); }
    struct ReplicaResults {
        std::vector<std::vector<int64_t>> ids;
        bool full_graph{};
    };
    ReplicaResults run_replicas(std::vector<StepPlan> plans);
    size_t replica_width() const { return workers_.size() / replica_count(); }

private:
    struct Slot {
        std::shared_ptr<ExecutionTicket> ticket;
        runtime::Tensor ids;
        size_t rows{};
    };
    ExecutionRing<Slot> ring_;
    std::vector<std::shared_ptr<ExecutionTicket>> replica_tickets_;
    runtime::Tensor cached_table_;
    uint64_t table_version_{};
    Input materialize(StepPlan plan);
    Output forward(const Input &input);
    void finalize_cache_before_compile();
    double static_fraction_{};
    size_t max_pages_{};

    enum class WeightState { Loading,
                             Finalizing,
                             Ready,
                             Failed };
    void compile_workers();

    std::vector<std::unique_ptr<RankWorker>> workers_;
    std::unique_ptr<RankBarrier> barrier_;
    distributed::CommunicationGroup communication_group_;
    std::unique_ptr<distributed::CommunicationGroup> graph_expert_group_;
    std::vector<std::unique_ptr<distributed::CommunicationGroup>> attention_groups_;
    std::unique_ptr<cache::CacheConfig> cache_config_;
    std::shared_ptr<infinilm::config::ModelConfig> model_config_;
    backends::AttentionBackend attention_backend_ = backends::AttentionBackend::Default;
    std::string weight_load_mode_ = "async";
    WeightState weight_state_ = WeightState::Loading;
    // An untouched engine is still used by the explicit skip_load test mode.
    // Once loading starts, a partial model may not execute.
    bool weight_load_started_ = false;
    std::unordered_set<std::string> loaded_weight_keys_;
    // A model instance submits one load, compile, cache reset or forward at a
    // time. RankWorker queues are not reentrant for concurrent callers.
    mutable std::mutex submission_mutex_;
    bool use_mla_{false};
    std::uint64_t nsa_pool_epoch_{0};
};

} // namespace infinilm::v2::engine
