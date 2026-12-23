#include "rank_worker.hpp"
#include <spdlog/spdlog.h>
#include <sstream>

namespace infinilm::v2::engine {
RankWorker::RankWorker(
    std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config,
    const distributed::RankInfo &rank_info,
    const cache::CacheConfig *cache_config,
    RankBarrier *barrier,
    bool enable_graph_compiling,
    backends::AttentionBackend attention_backend,
    std::uint64_t nsa_pool_epoch, GraphCaptureOptions graphs, std::optional<ExpertParallel> experts)
    : executor_(std::move(infinilm_config), rank_info, cache_config, barrier, enable_graph_compiling, attention_backend, nsa_pool_epoch, std::move(graphs), std::move(experts)),
      thread_(&RankWorker::thread_loop, this) {}

RankWorker::~RankWorker() { close(); }

void RankWorker::check_failure() const {
    if (failure_) {
        std::rethrow_exception(failure_);
    }
    if (should_exit_) {
        throw std::runtime_error("V2 rank worker stopped");
    }
}

void RankWorker::wait_for_init() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return init_done_ || should_exit_; });
    check_failure();
}

std::string RankWorker::info() const { return executor_.rank().to_string(); }

void RankWorker::submit(Job job) {
    {
        std::lock_guard lock(mutex_);
        check_failure();
        if (!init_done_ || !job_done_) {
            throw std::logic_error("V2 rank already has a pending command");
        }
        job_done_ = false;
        pending_.emplace(std::move(job));
    }
    cv_.notify_one();
}

void RankWorker::wait() {
    std::unique_lock lock(mutex_);
    cv_.wait(lock, [&] { return job_done_ || should_exit_; });
    check_failure();
}

void RankWorker::load_param(const std::string &name, const runtime::Tensor &value) {
    Job job(Command::LOAD);
    job.name = name;
    job.param = value;
    submit(std::move(job));
    wait();
}
void RankWorker::load_params(const std::unordered_map<std::string, runtime::Tensor> &params, bool strict) {
    Job job(Command::LOAD_BATCH);
    job.params = params;
    job.strict = strict;
    submit(std::move(job));
    wait();
}
void RankWorker::process_weights_after_loading() {
    submit(Job(Command::PREPROCESS));
    wait();
}
void RankWorker::validate_w4_weights() {
    submit(Job(Command::VALIDATE_W4));
    wait();
}
void RankWorker::prepare_w4_weights() {
    submit(Job(Command::PREPARE_W4));
    wait();
}
void RankWorker::commit_w4_weights() {
    submit(Job(Command::COMMIT_W4));
    wait();
}

void RankWorker::run(const Input &args) {
    Job job(Command::RUN);
    job.input = args;
    submit(std::move(job));
}
void RankWorker::compile() {
    if (executor_.pool_epoch()) {
        throw std::invalid_argument("NSA COMPILE rejected before compiler/cache touch");
    }
    submit(Job(Command::COMPILE));
}
void RankWorker::reset_cache(const cache::CacheConfig *config, std::uint64_t epoch) {
    if (executor_.pool_epoch() && (!epoch || epoch == executor_.pool_epoch())) {
        throw std::invalid_argument("NSA reset requires a new native pool epoch");
    }
    Job job(Command::RESET_CACHE);
    job.cache = config->unique_copy();
    job.epoch = epoch;
    submit(std::move(job));
}
size_t RankWorker::kv_page_budget(double fraction) const { return executor_.kv_page_budget(fraction); }
std::uint64_t RankWorker::get_nsa_pool_epoch() {
    wait();
    return executor_.pool_epoch();
}
RankWorker::Output RankWorker::get_output() {
    std::lock_guard lock(mutex_);
    check_failure();
    if (!job_done_) {
        throw std::logic_error("V2 output not yet submitted");
    }
    return executor_.output();
}
std::vector<runtime::Tensor> RankWorker::get_kv_cache() {
    wait();
    if (executor_.pool_epoch()) {
        throw std::invalid_argument("NSA borrowed KV writer unsupported");
    }
    return executor_.kv_cache();
}
std::unordered_map<std::string, weights::Weight> RankWorker::state_dict() {
    wait();
    return executor_.state_dict();
}
std::vector<std::string> RankWorker::state_dict_keys() {
    wait();
    return executor_.state_dict_keys();
}
std::vector<std::string> RankWorker::state_required_keys() {
    wait();
    return executor_.state_required_keys();
}

void RankWorker::request_stop() noexcept {
    {
        std::lock_guard lock(mutex_);
        should_exit_ = true;
    }
    cv_.notify_all();
}
void RankWorker::join() noexcept {
    if (thread_.joinable()) {
        thread_.join();
    }
    if (executor_.undrained()) {
        std::terminate();
    }
}
void RankWorker::close() {
    request_stop();
    join();
}

void RankWorker::execute(Job &job) {
    using Phase = RankExecutor::WeightPhase;
    switch (job.command) {
    case Command::LOAD:
        return executor_.load_param(job.name, job.param);
    case Command::LOAD_BATCH:
        return executor_.load_params(job.params, job.strict);
    case Command::PREPROCESS:
        return executor_.preprocess();
    case Command::VALIDATE_W4:
        return executor_.finalize_w4(Phase::Validate);
    case Command::PREPARE_W4:
        return executor_.finalize_w4(Phase::Prepare);
    case Command::COMMIT_W4:
        return executor_.finalize_w4(Phase::Commit);
    case Command::RUN:
        return executor_.run(job.input);
    case Command::RESET_CACHE:
        return executor_.reset_cache(job.cache.get(), job.epoch);
    case Command::COMPILE:
        return executor_.compile();
    }
    throw std::logic_error("unknown V2 rank command");
}

void RankWorker::thread_loop() {
    try {
        executor_.initialize();
        std::unique_lock lock(mutex_);
        init_done_ = true;
        cv_.notify_all();
        while (true) {
            cv_.wait(lock, [&] { return pending_ || should_exit_; });
            if (should_exit_) {
                break;
            }
            {
                Job job = std::move(*pending_);
                pending_.reset();
                lock.unlock();
                execute(job);
            } // Release borrowed weight owners before acknowledging completion.
            lock.lock();
            job_done_ = true;
            cv_.notify_all();
        }
        lock.unlock();
        executor_.shutdown();
    } catch (...) {
        auto error = std::current_exception();
        executor_.on_failure(error);
        {
            std::lock_guard lock(mutex_);
            failure_ = error;
            should_exit_ = true;
        }
        cv_.notify_all();
        try {
            std::rethrow_exception(error);
        } catch (const std::exception &e) { spdlog::error("[{}] V2 worker failed: {}", info(), e.what()); } catch (...) {
            spdlog::error("[{}] unknown V2 worker failure", info());
        }
    }
}
} // namespace infinilm::v2::engine
