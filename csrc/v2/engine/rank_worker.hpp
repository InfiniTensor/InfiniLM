#pragma once

#include "rank_executor.hpp"
#include <condition_variable>
#include <mutex>
#include <thread>

namespace infinilm::v2::engine {

// Single-slot thread mailbox. Device state lives exclusively in RankExecutor.
class RankWorker {
    enum class Command {
        LOAD,
        LOAD_BATCH,
        PREPROCESS,
        VALIDATE_W4,
        PREPARE_W4,
        COMMIT_W4,
        RUN,
        RESET_CACHE,
        COMPILE
    };

public:
    using Input = RankExecutor::Input;
    using Output = RankExecutor::Output;
    RankWorker(std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config,
               const distributed::RankInfo &rank_info,
               const cache::CacheConfig *cache_config,
               RankBarrier *barrier,
               bool enable_graph_compiling,
               backends::AttentionBackend attention_backend,
               std::uint64_t nsa_pool_epoch = 0, GraphCaptureOptions graphs = {}, std::optional<ExpertParallel> experts = std::nullopt);

    void wait_for_init();

    ~RankWorker();

    // Submit a parameter load job and wait until the load completes on the worker thread.
    void load_param(const std::string &name,
                    const infinilm::runtime::Tensor &param);

    void load_params(const std::unordered_map<std::string, infinilm::runtime::Tensor> &params, bool strict = true);

    void process_weights_after_loading();
    size_t kv_page_budget(double fraction) const;
    void validate_w4_weights();
    void prepare_w4_weights();
    void commit_w4_weights();

    // return the parameters (i.e. weights and biases).
    std::unordered_map<std::string, infinilm::weights::Weight> state_dict();

    std::vector<std::string> state_dict_keys();
    std::vector<std::string> state_required_keys();

    // Submit a run (forward + sampling) job.
    size_t decode_bucket(size_t rows) const { return executor_.decode_bucket(rows); }
    void run(const Input &args);

    // Reset the internal cache with a new configuration
    void reset_cache(const cache::CacheConfig *new_config, std::uint64_t nsa_pool_epoch = 0);
    std::uint64_t get_nsa_pool_epoch();

    std::vector<infinilm::runtime::Tensor> get_kv_cache();

    // Compile the model graph if enabled.
    void compile();

    // Wait until run job completes. The result can be retrieved with get_output().
    void wait();

    // Request worker shutdown and join the thread.
    void close();
    void request_stop() noexcept;
    void join() noexcept;

    // Thread-safe accessor for last output produced by RUN.
    Output get_output();

    std::string info() const;

private:
    struct Job {
        explicit Job(Command op) : command(op) {}
        Command command;
        std::string name;
        runtime::Tensor param;
        std::unordered_map<std::string, runtime::Tensor> params;
        bool strict = true;
        Input input;
        std::unique_ptr<cache::CacheConfig> cache;
        std::uint64_t epoch = 0;
    };

    void thread_loop();
    void submit(Job job);
    void execute(Job &job);
    void check_failure() const;

    RankExecutor executor_;
    std::mutex mutex_;
    std::condition_variable cv_;
    std::optional<Job> pending_;
    bool job_done_ = true;
    bool should_exit_ = false;
    bool init_done_ = false;
    std::exception_ptr failure_;
    std::thread thread_;
};
} // namespace infinilm::v2::engine
