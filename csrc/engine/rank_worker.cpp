#include "rank_worker.hpp"
#include "../models/model_factory.hpp"
#include "infinicore/ops.hpp"
#include "infinicore/ops/distributed/send_recv.hpp"
#include <cstdio>
#include <cstdlib>
#include <dlfcn.h>
#include <infinirt_prof.h>
#include <spdlog/spdlog.h>
#include <stdexcept>
#include <unordered_map>

namespace {

// cudaProfilerStart only arms the calling context. Each rank thread has its own,
// so the sample sets IXSYS_PROFILE_ARMED after warmup and every worker starts here.
void ixsys_arm_profiler() {
    static thread_local bool started = false;
    if (started) {
        return;
    }
    const char *armed = std::getenv("IXSYS_PROFILE_ARMED");
    if (armed == nullptr || armed[0] == '\0' || armed[0] == '0') {
        return;
    }
    void *lib = dlopen("libcudart.so", RTLD_NOW | RTLD_GLOBAL);
    if (lib == nullptr) {
        lib = dlopen("libcudart.so.10.2", RTLD_NOW | RTLD_GLOBAL);
    }
    if (lib == nullptr) {
        return;
    }
    using StartFn = int (*)();
    auto start = reinterpret_cast<StartFn>(dlsym(lib, "cudaProfilerStart"));
    if (start == nullptr || start() != 0) {
        return;
    }
    std::fprintf(stderr, "PROFILER_START_RANK\n");
    std::fflush(stderr);
    started = true;
}

} // namespace

namespace infinilm::engine {

RankWorker::RankWorker(
    std::shared_ptr<infinilm::global_state::InfinilmConfig> infinilm_config,
    const distributed::RankInfo &rank_info,
    const cache::CacheConfig *cache_config,
    RankBarrier *barrier,
    bool enable_graph_compiling,
    backends::AttentionBackend attention_backend)
    : infinilm_config_(infinilm_config),
      model_config_(infinilm_config->model_config),
      rank_info_(rank_info),
      attention_backend_(attention_backend),
      enable_graph_compiling_(enable_graph_compiling),
      job_cmd_(Command::INIT),
      has_job_(false),
      job_done_(false),
      should_exit_(false),
      init_done_(false),
      rng_(std::random_device{}()),
      barrier_(barrier) {
    if (cache_config != nullptr) {
        pending_cache_config_ = cache_config->unique_copy();
    }
    // start the thread
    thread_ = std::thread(&RankWorker::thread_loop, this);
}

void RankWorker::wait_for_init() {
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return init_done_ || should_exit_; });
    if (should_exit_) {
        throw std::runtime_error("RankWorker failed to initialize");
    }
}

RankWorker::~RankWorker() {
    close();
}

std::string RankWorker::info() const {
    std::stringstream ss;

    ss << "RankWorker{";

    // Rank related
    ss << rank_info_.to_string() << " ";

    // Flags
    ss << "| init_done: " << (init_done_ ? "true" : "false") << " ";
    ss << "| should_exit: " << (should_exit_ ? "true" : "false") << " ";
    ss << "| has_job: " << (has_job_ ? "true" : "false") << " ";
    ss << "| job_done: " << (job_done_ ? "true" : "false") << " ";

    ss << "}";

    return ss.str();
}

//------------------------------------------------------
// load_param -- synchronous (blocks until worker finishes loading)
//------------------------------------------------------
void RankWorker::load_param(const std::string &name,
                            const infinicore::Tensor &param) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // If the worker is stopping, don't submit new jobs.
        if (should_exit_) {
            throw std::runtime_error("RankWorker is closing; cannot load_param");
        }

        pending_param_name_ = name;
        pending_param_ = param;

        job_cmd_ = Command::LOAD;
        has_job_ = true;
        job_done_ = false;
    }
    cv_.notify_all();

    // Wait for job completion
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return job_done_ || should_exit_; });

    if (should_exit_) {
        throw std::runtime_error("RankWorker stopped while loading parameter");
    }
}

//------------------------------------------------------
// load_params -- synchronous batch load
//------------------------------------------------------
void RankWorker::load_params(const std::unordered_map<std::string, infinicore::Tensor> &params, bool strict) {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (should_exit_) {
            throw std::runtime_error("RankWorker is closing; cannot load_params");
        }

        pending_params_ = params;
        pending_params_strict_ = strict;
        job_cmd_ = Command::LOAD_BATCH;
        has_job_ = true;
        job_done_ = false;
    }
    cv_.notify_all();

    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return job_done_ || should_exit_; });

    if (should_exit_) {
        throw std::runtime_error("RankWorker stopped while loading parameters");
    }
}

//------------------------------------------------------
// process_weights_after_loading -- asynchronous
//------------------------------------------------------
void RankWorker::process_weights_after_loading() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        // If the worker is stopping, don't submit new jobs.
        if (should_exit_) {
            throw std::runtime_error("RankWorker is closing; cannot process_weights_after_loading");
        }

        job_cmd_ = Command::PREPROCESS;
        has_job_ = true;
        job_done_ = false;
    }
    cv_.notify_all();

    // Wait for job completion
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return job_done_ || should_exit_; });

    if (should_exit_) {
        throw std::runtime_error("RankWorker stopped while processing weights");
    }
}

//------------------------------------------------------
// state_dict --
//------------------------------------------------------
std::unordered_map<std::string, infinicore::nn::Parameter> RankWorker::state_dict() {
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return init_done_ || should_exit_; });

    if (!model_) {
        throw std::runtime_error("state_dict called before model initialization");
    }

    return model_->state_dict();
}

std::vector<std::string> RankWorker::state_dict_keys() {
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return init_done_ || should_exit_; });

    if (!model_) {
        throw std::runtime_error("state_dict_keys called before model initialization");
    }

    return model_->state_dict_keys();
}

//------------------------------------------------------
// run -- asynchronous
//------------------------------------------------------
void RankWorker::run(const Input &args) {
    std::lock_guard<std::mutex> lock(mutex_);

    if (should_exit_) {
        throw std::runtime_error("RankWorker is closing; cannot run");
    }

    pending_args_ = args;
    job_cmd_ = Command::RUN;
    has_job_ = true;
    job_done_ = false;

    cv_.notify_all();
}

//------------------------------------------------------
// compile -- asynchronous
//------------------------------------------------------
void RankWorker::compile() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (should_exit_) {
        throw std::runtime_error("RankWorker is closing; cannot run");
    }

    job_cmd_ = Command::COMPILE;
    has_job_ = true;
    job_done_ = false;
    cv_.notify_all();
}

//------------------------------------------------------
// wait -- asynchronous
//------------------------------------------------------
void RankWorker::wait() {
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return job_done_ || should_exit_; });

    if (should_exit_) {
        throw std::runtime_error("RankWorker stopped during run");
    }
}

void RankWorker::reset_cache(const cache::CacheConfig *new_config) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (should_exit_) {
        throw std::runtime_error("RankWorker is closing; cannot reset_cache");
    }

    // Store both the position and the new config
    pending_cache_config_ = new_config->unique_copy();
    job_cmd_ = Command::RESET_CACHE;
    has_job_ = true;
    job_done_ = false;
    cv_.notify_all();
}

//------------------------------------------------------
// get kv cache
//------------------------------------------------------
std::vector<infinicore::Tensor> RankWorker::get_kv_cache() {
    std::unique_lock<std::mutex> lk(mutex_);
    cv_.wait(lk, [&] { return init_done_ || should_exit_; });

    if (should_exit_) {
        throw std::runtime_error("RankWorker stopped; cannot get_cache_vec");
    }

    ASSERT(forward_context_.kv_cache_vec.size() > 0 && "RankWorker::get_kv_cache(): kv_cache_vec is empty");

    return forward_context_.kv_cache_vec;
}

//------------------------------------------------------
// close -- request shutdown and join thread
//------------------------------------------------------
void RankWorker::close() {
    {
        std::lock_guard<std::mutex> lock(mutex_);
        should_exit_ = true;
        has_job_ = false; // don't keep old jobs pending
        job_cmd_ = Command::STOP;
    }
    cv_.notify_all();

    if (thread_.joinable()) {
        thread_.join();
    }
}

//------------------------------------------------------
// get_output (thread safe)
//------------------------------------------------------
RankWorker::Output RankWorker::get_output() {
    std::lock_guard<std::mutex> lock(mutex_);
    return output_;
}

//------------------------------------------------------
// thread_loop
//------------------------------------------------------
void RankWorker::thread_loop() {
    try {
        {
            std::lock_guard<std::mutex> lk(mutex_);

            // Initialize device & model outside of holding the main mutex to avoid blocking callers.
            infinicore::context::setDevice(rank_info_.device);

            // Initialize global enviromnet.
            infinilm::global_state::initialize_model_parallel(rank_info_);
            infinilm::global_state::initialize_forward_context(forward_context_);
            infinilm::global_state::initialize_infinilm_config(infinilm_config_);

            // Create model using factory (may be expensive)
            model_ = InfinilmModelFactory::createModel(
                model_config_,
                rank_info_.device,
                pending_cache_config_ != nullptr ? pending_cache_config_.get() : nullptr);
            if (enable_graph_compiling_ && rank_info_.pp_size == 1) {
                compiler_ = std::make_unique<GeneralCompiler>(model_, barrier_);
            }

            init_done_ = true;
        }
        cv_.notify_all();

        // Main loop: wait for jobs or exit
        while (true) {
            Command local_cmd = Command::INIT;
            std::string local_param_name;
            infinicore::Tensor local_param;
            std::unordered_map<std::string, infinicore::Tensor> local_params;
            bool local_params_strict = true;
            Input local_args;
            std::unique_ptr<cache::CacheConfig> local_cache_config;

            // Wait for a job or exit
            {
                std::unique_lock<std::mutex> lk(mutex_);
                cv_.wait(lk, [&] { return has_job_ || should_exit_; });

                if (should_exit_) {
                    break;
                }

                // capture job data and clear has_job_
                local_cmd = job_cmd_;
                if (local_cmd == Command::LOAD) {
                    local_param_name = pending_param_name_;
                    local_param = pending_param_;
                } else if (local_cmd == Command::LOAD_BATCH) {
                    local_params = std::move(pending_params_);
                    // strict is copied with the batch because loading runs on
                    // the worker thread after the caller releases the mutex.
                    local_params_strict = pending_params_strict_;
                    pending_params_strict_ = true;
                    pending_params_.clear();
                } else if (local_cmd == Command::PREPROCESS) {

                } else if (local_cmd == Command::RUN) {
                    local_args = pending_args_;
                } else if (local_cmd == Command::RESET_CACHE) {
                    if (pending_cache_config_ != nullptr) {
                        local_cache_config = pending_cache_config_->unique_copy();
                    }
                }
                // mark job as being processed
                has_job_ = false;
                job_done_ = false;
            } // unlock mutex while executing the job

            // Execute job outside the lock
            if (local_cmd == Command::LOAD) {
                try {
                    if (!model_->try_load_parameter(local_param_name, local_param)) {
                        model_->load_parameter(local_param_name, local_param);
                    }
                } catch (const std::exception &e) {
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        should_exit_ = true;
                        job_done_ = true;
                    }
                    cv_.notify_all();
                    spdlog::error("[{}] exception during load_parameter_: {}\n", info(), e.what());
                    break;
                }

                // signal completion
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    job_done_ = true;
                }
                cv_.notify_all();

            } else if (local_cmd == Command::LOAD_BATCH) {
                try {
                    std::unordered_map<std::string, infinicore::Tensor> regular_params;
                    for (const auto &entry : local_params) {
                        if (!model_->try_load_parameter(entry.first, entry.second)) {
                            regular_params.emplace(entry.first, entry.second);
                        }
                    }
                    model_->load_parameters_no_sync(regular_params, local_params_strict);
                    infinicore::context::syncStream();
                } catch (const std::exception &e) {
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        should_exit_ = true;
                        job_done_ = true;
                    }
                    cv_.notify_all();
                    spdlog::error("[{}] exception during load_parameters_: {}\n", info(), e.what());
                    break;
                }

                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    job_done_ = true;
                }
                cv_.notify_all();

            } else if (local_cmd == Command::PREPROCESS) {
                // Handle preprocess command
                try {
                    model_->process_weights_after_loading();
                    infinicore::context::syncStream();
                    infinicore::context::trimMemory();
                } catch (const std::exception &e) {
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        should_exit_ = true;
                        job_done_ = true;
                    }
                    cv_.notify_all();
                    spdlog::error("[{}] exception during process_weights_after_loading_: {}\n", info(), e.what());
                    break;
                }

                // signal completion
                {
                    std::lock_guard<std::mutex> lk(mutex_);
                    job_done_ = true;
                }
                cv_.notify_all();
            } else if (local_cmd == Command::RUN) {
                try {
                    ixsys_arm_profiler();
                    {
                        std::lock_guard<std::mutex> lk(mutex_);

                        infinicore::Tensor logits;
                        infinicore::Tensor hidden_states;
                        infinicore::Tensor pre_sampled_ids;
                        const bool prof_graph = infinirt_prof::is_active() && (rank_info_.tp_rank == 0);
                        uint64_t graph_sub_t0 = 0;
                        bool used_graph_replay = false;
                        static thread_local uint64_t s_prev_sync_end_ns = 0;
                        // All-position speculative/MTP runs need eager mode because
                        // hidden states are not part of compiled graph outputs.
                        if (!local_args.sample_all_positions && compiler_ != nullptr && rank_info_.pp_size == 1) {
                            if (prof_graph) {
                                graph_sub_t0 = infinirtSpecProfNowNs();
                            }
                            auto [graph, output] = compiler_->get_compiled(local_args.to_model_input(infinicore::Device::cpu()));
                            if (graph != nullptr && output != nullptr) {
                                graph->run();
                                logits = output->logits;
                                used_graph_replay = true;
                            }
                        }
                        // Fall back to eager mode
                        if (!logits) {
                            auto model_args = local_args.to_model_input(rank_info_.device);
                            auto model_output = model_->forward(model_args);
                            logits = model_output.logits;
                            hidden_states = model_output.hidden_states;
                            pre_sampled_ids = model_output.sampled_ids;
                        }

                        if (rank_info_.pp_size > 1 && rank_info_.pp_stage + 1 != rank_info_.pp_size) {
                            infinicore::Tensor output_ids;
                            if (rank_info_.pp_stage == 0 && rank_info_.tp_rank == 0) {
                                // The last PP stage samples tokens. Return them
                                // directly to stage-0/rank-0, which owns the
                                // scheduler and user-facing request lifecycle.
                                const size_t n_req = local_args.input_offsets.value()->size(0) - 1;
                                const auto *input_offsets = reinterpret_cast<const int32_t *>(local_args.input_offsets.value()->data());
                                const size_t n_out = local_args.sample_all_positions
                                                       ? static_cast<size_t>(input_offsets[n_req])
                                                       : n_req;
                                output_ids = infinicore::op::distributed::recv(
                                    {n_out},
                                    infinicore::DataType::I64,
                                    rank_info_.device,
                                    (rank_info_.pp_size - 1) * rank_info_.tp_size,
                                    rank_info_.world_comm);
                                output_ids = output_ids->to(infinicore::Device::cpu());
                                infinicore::context::syncStream();
                            }
                            output_ = Output{
                                output_ids,
                                logits,
                                hidden_states};
                            job_done_ = true;
                            cv_.notify_all();
                            continue;
                        }

                        // Random sampling (rank 0 only)
                        if (rank_info_.tp_rank == 0) {
                            auto temperature{local_args.temperature};
                            auto top_p{local_args.top_p};
                            auto top_k{local_args.top_k};

                            const auto &logits_shape{logits->shape()};
                            const auto &vocab_size{logits_shape[2]};
                            const auto &total_len{logits_shape[1]};
                            const auto &batch_size{logits_shape[0]};

                            auto n_req = local_args.input_offsets.value()->size(0) - 1;
                            int32_t *input_offsets = (int32_t *)local_args.input_offsets.value()->data();

                            const bool sample_all_positions = local_args.sample_all_positions;
                            const size_t logits_positions = batch_size * total_len;
                            const bool logits_are_last_token_only = !sample_all_positions && logits_positions == n_req;
                            const size_t n_out = sample_all_positions ? static_cast<size_t>(input_offsets[n_req]) : n_req;
                            infinicore::Tensor output_ids;
                            const bool use_pre_sampled = (top_k == 1)
                                && pre_sampled_ids
                                && pre_sampled_ids->dtype() == infinicore::DataType::I64
                                && pre_sampled_ids->numel() == n_out;
                            if (use_pre_sampled) {
                                output_ids = pre_sampled_ids;
                                if (rank_info_.pp_size > 1) {
                                    auto dev_ids = output_ids->device().getType() == infinicore::Device::Type::CPU
                                                       ? output_ids->to(rank_info_.device)
                                                       : output_ids;
                                    infinicore::op::distributed::send(
                                        dev_ids,
                                        0,
                                        rank_info_.world_comm);
                                }
                                if (output_ids->device().getType() != infinicore::Device::Type::CPU) {
                                    output_ids = output_ids->to(infinicore::Device::cpu());
                                    infinicore::context::syncStream();
                                }
                            } else {
                                using ArgmaxBF16Fn = infiniStatus_t (*)(int64_t *, const void *, uint32_t, uint32_t, infinirtStream_t);
                                static ArgmaxBF16Fn s_argmax_bf16_fn = reinterpret_cast<ArgmaxBF16Fn>(
                                    dlsym(RTLD_DEFAULT, "infinirtIluvatarArgmaxBF16Batched"));
                                const bool use_batched_bf16_argmax = (top_k == 1)
                                    && (rank_info_.pp_size == 1)
                                    && (s_argmax_bf16_fn != nullptr)
                                    && (logits_are_last_token_only || sample_all_positions)
                                    && (logits->dtype() == infinicore::DataType::BF16)
                                    && logits->is_contiguous()
                                    && (logits_positions == n_out);

                                if (use_batched_bf16_argmax) {
                                    static thread_local infinicore::Tensor s_dev_ids;
                                    if (!s_dev_ids || s_dev_ids->numel() < n_out) {
                                        s_dev_ids = infinicore::Tensor::empty(
                                            {std::max<size_t>(n_out, 64)}, infinicore::DataType::I64, rank_info_.device);
                                    }
                                    infinicore::context::setDevice(rank_info_.device);
                                    if (s_argmax_bf16_fn(
                                            reinterpret_cast<int64_t *>(s_dev_ids->data()),
                                            logits->data(),
                                            static_cast<uint32_t>(n_out),
                                            static_cast<uint32_t>(vocab_size),
                                            infinicore::context::getStream())
                                        != INFINI_STATUS_SUCCESS) {
                                        throw std::runtime_error("infinirtIluvatarArgmaxBF16Batched failed");
                                    }
                                    output_ids = infinicore::Tensor::empty({n_out}, infinicore::DataType::I64, infinicore::Device::cpu());
                                    if (prof_graph && used_graph_replay) {
                                        const uint64_t sub_t1 = infinirtSpecProfNowNs();
                                        const uint64_t api_ns = sub_t1 >= graph_sub_t0 ? (sub_t1 - graph_sub_t0) : 0ULL;
                                        infinirtSpecProfRecord(INFINI_PROF_KERNEL_LAUNCH, INFINI_PROF_LAYER_RUNTIME,
                                                               INFINI_PROF_TS_STEADY_CLOCK, 0, graph_sub_t0, api_ns,
                                                               static_cast<int32_t>(n_out), 5, 1, 1u, "batch_submit_api");
                                        if (s_prev_sync_end_ns > 0 && sub_t1 >= s_prev_sync_end_ns) {
                                            const uint64_t win_ns = sub_t1 - s_prev_sync_end_ns;
                                            if (win_ns < 50000000ULL) {
                                                infinirtSpecProfRecord(INFINI_PROF_KERNEL_LAUNCH, INFINI_PROF_LAYER_RUNTIME,
                                                                       INFINI_PROF_TS_STEADY_CLOCK, 0, s_prev_sync_end_ns, win_ns,
                                                                       static_cast<int32_t>(n_out), 5, 1, 1u, "batch_submit_window");
                                            }
                                        }
                                    }
                                    infinicore::context::setDevice(rank_info_.device);
                                    infinicore::context::memcpyD2H(
                                        output_ids->data(), s_dev_ids->data(), n_out * sizeof(int64_t));
                                    if (prof_graph) {
                                        s_prev_sync_end_ns = infinirtSpecProfNowNs();
                                    }
                                } else {
                                    output_ids = infinicore::Tensor::empty({n_out}, infinicore::DataType::I64, rank_info_.device);

                                    for (size_t i{0}; i < n_out; ++i) {
                                        size_t score_idx = i;
                                        if (!sample_all_positions && !logits_are_last_token_only) {
                                            score_idx = static_cast<size_t>(input_offsets[i + 1] - 1);
                                        }
                                        auto score{logits->view({logits_positions, vocab_size})->narrow({{0, score_idx, 1}})->view({vocab_size})};
                                        auto out{output_ids->narrow({{0, i, 1}})->view({})};
                                        float random_val = std::uniform_real_distribution<float>(0, 1)(rng_);
                                        infinicore::op::random_sample_(
                                            out, score, random_val, top_p, top_k, temperature);
                                    }

                                    if (rank_info_.pp_size > 1) {
                                        infinicore::op::distributed::send(
                                            output_ids,
                                            0,
                                            rank_info_.world_comm);
                                    }

                                    output_ids = output_ids->to(infinicore::Device::cpu());

                                    infinicore::context::syncStream();
                                }
                            }

                            auto out{Output{output_ids, logits, hidden_states}};

                            output_ = std::move(out);
                        }

                        job_done_ = true;
                    }
                    cv_.notify_all();

                } catch (const std::exception &e) {
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        should_exit_ = true;
                        job_done_ = true;
                    }
                    cv_.notify_all();
                    spdlog::error("[{}] exception during forward: {}\n", info(), e.what());
                    break;
                }
            } else if (local_cmd == Command::RESET_CACHE) {
                try {
                    model_->reset_cache(local_cache_config != nullptr ? local_cache_config.get() : nullptr);
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        job_done_ = true;
                    }
                    cv_.notify_all();

                } catch (const std::exception &e) {
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        should_exit_ = true;
                        job_done_ = true;
                    }
                    cv_.notify_all();
                    spdlog::error("[{}] exception during reset_cache: {}\n", info(), e.what());
                    break;
                }
            } else if (local_cmd == Command::COMPILE) {
                try {
                    if (compiler_ != nullptr) {
                        compiler_->compile();
                    }
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        job_done_ = true;
                    }
                    cv_.notify_all();

                } catch (const std::exception &e) {
                    {
                        std::lock_guard<std::mutex> lk(mutex_);
                        should_exit_ = true;
                        job_done_ = true;
                    }
                    cv_.notify_all();
                    spdlog::error("[{}] exception during compile: {}\n", info(), e.what());
                    break;
                }

            } else {
                // Shouldn't reach here (no-op)
            }
        } // while
        // Some clean up should be done before exiting the thread
        compiler_.reset();
    } catch (const std::exception &e) {
        // Top-level exception: ensure any waiters are woken and the thread exits cleanly.
        {
            std::lock_guard<std::mutex> lk(mutex_);
            init_done_ = true;
            should_exit_ = true;
            job_done_ = true;
        }
        cv_.notify_all();
        spdlog::error("[{}] fatal exception in thread_loop: {} \n", info(), e.what());
    }
}

} // namespace infinilm::engine
