#include "infer_engine.hpp"

#include "batch_input_builder.hpp"

#include "../../runtime/device.hpp"
#include "../../runtime/dtype.hpp"
#include "../../runtime/tensor.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

#include <spdlog/spdlog.h>

namespace infinilm::v2 {
namespace {

using Clock = std::chrono::steady_clock;

double milliseconds(Clock::duration duration) {
    return std::chrono::duration<double, std::milli>(duration).count();
}

} // namespace

NativeServingEngine::NativeServingEngine(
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
    std::size_t max_num_batched_tokens)
    : InferEngine(
        config_str,
        distributed_config,
        device_type,
        cache_config,
        enable_graph_compiling,
        attention_backend,
        kv_cache_dtype,
        use_mla,
        weight_load_mode,
        pre_transpose),
      num_blocks_(cache_config == nullptr ? 0 : cache_config->num_blocks()),
      block_size_(cache_config == nullptr ? 0 : cache_config->block_size()),
      max_batch_size_(cache_config == nullptr ? 0 : cache_config->max_batch_size()),
      max_num_batched_tokens_(max_num_batched_tokens),
      block_allocator_(num_blocks_) {
    if (cache_config == nullptr || num_blocks_ == 0 || block_size_ == 0 || max_batch_size_ == 0) {
        throw std::invalid_argument("NativeServingEngine requires a nonempty paged KV cache");
    }
    if (max_num_batched_tokens_ == 0) {
        throw std::invalid_argument("max_num_batched_tokens must be positive");
    }
    if (distributed_config.pp_size != 1) {
        throw std::invalid_argument("NativeServingEngine V2 does not support pipeline parallelism yet");
    }
    if (model_config_->get<std::size_t>("position_id_axes") != 1) {
        throw std::invalid_argument("NativeServingEngine V2 currently supports one-dimensional position IDs");
    }
}

NativeServingEngine::~NativeServingEngine() {
    close();
}

void NativeServingEngine::start() {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    rethrow_failure_locked();
    if (scheduler_started_) {
        return;
    }
    stopping_ = false;
    scheduler_started_ = true;
    scheduler_start_time_ = Clock::now();
    previous_step_end_ = scheduler_start_time_;
    last_log_time_ = scheduler_start_time_;
    scheduler_thread_ = std::thread(&NativeServingEngine::scheduler_loop, this);
    spdlog::info(
        "Native scheduler V2 started: max_batch_size={}, max_batched_tokens={}, "
        "paged_blocks={}, block_size={}",
        max_batch_size_,
        max_num_batched_tokens_,
        num_blocks_,
        block_size_);
}

void NativeServingEngine::close() {
    {
        std::lock_guard<std::mutex> lock(scheduler_mutex_);
        if (!scheduler_started_) {
            return;
        }
        stopping_ = true;
    }
    scheduler_cv_.notify_all();
    event_cv_.notify_all();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    scheduler_started_ = false;
}

void NativeServingEngine::submit(
    std::string request_id,
    std::vector<std::int64_t> prompt_token_ids,
    std::size_t max_new_tokens,
    std::vector<std::int64_t> eos_token_ids,
    bool ignore_eos,
    float temperature,
    float top_p,
    int top_k,
    double server_pre_submit_ms) {
    if (request_id.empty() || prompt_token_ids.empty()) {
        throw std::invalid_argument("request_id and prompt_token_ids must be nonempty");
    }
    if (max_new_tokens == 0 || prompt_token_ids.size() > max_num_batched_tokens_) {
        throw std::invalid_argument("request token limits exceed the V2 scheduler budget");
    }
    if (!std::isfinite(temperature) || temperature < 0.0f || !std::isfinite(top_p)
        || top_p < 0.0f || top_p > 1.0f || top_k <= 0 || !std::isfinite(server_pre_submit_ms)
        || server_pre_submit_ms < 0.0) {
        throw std::invalid_argument("invalid sampling parameters");
    }
    const std::size_t maximum_blocks = (prompt_token_ids.size() + max_new_tokens + block_size_ - 1) / block_size_;
    if (maximum_blocks > num_blocks_) {
        throw std::invalid_argument("request maximum sequence length exceeds the paged cache");
    }

    auto request = std::make_shared<Request>();
    request->request_id = std::move(request_id);
    request->prompt_token_ids = std::move(prompt_token_ids);
    request->max_new_tokens = max_new_tokens;
    request->eos_token_ids = std::move(eos_token_ids);
    request->ignore_eos = ignore_eos;
    request->temperature = temperature;
    request->top_p = top_p;
    request->top_k = top_k;
    request->admitted_at = Clock::now();
    request->server_pre_submit_ms = server_pre_submit_ms;

    {
        std::lock_guard<std::mutex> lock(scheduler_mutex_);
        rethrow_failure_locked();
        if (!scheduler_started_ || stopping_) {
            throw std::logic_error("NativeServingEngine is not running");
        }
        if (requests_.count(request->request_id) != 0) {
            throw std::invalid_argument("duplicate native scheduler request ID");
        }
        requests_.emplace(request->request_id, request);
        waiting_queue_.push_back(std::move(request));
    }
    scheduler_cv_.notify_one();
}

bool NativeServingEngine::abort(const std::string &request_id) {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    auto iterator = requests_.find(request_id);
    if (iterator == requests_.end()) {
        return false;
    }
    iterator->second->aborted.store(true, std::memory_order_relaxed);
    scheduler_cv_.notify_one();
    return true;
}

std::vector<NativeServingEngine::Event>
NativeServingEngine::poll(std::size_t max_events, std::size_t timeout_ms) {
    if (max_events == 0) {
        throw std::invalid_argument("max_events must be positive");
    }
    std::unique_lock<std::mutex> lock(scheduler_mutex_);
    event_cv_.wait_for(lock, std::chrono::milliseconds(timeout_ms), [&] {
        return !events_.empty() || scheduler_failure_ != nullptr || stopping_;
    });
    if (events_.empty()) {
        rethrow_failure_locked();
    }
    std::vector<Event> result;
    result.reserve(std::min(max_events, events_.size()));
    while (!events_.empty() && result.size() < max_events) {
        result.push_back(std::move(events_.front()));
        events_.pop_front();
    }
    return result;
}

std::unordered_map<std::string, double> NativeServingEngine::stats() const {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    const double elapsed = scheduler_started_
                             ? std::chrono::duration<double>(Clock::now() - scheduler_start_time_).count()
                             : 0.0;
    return {
        {"waiting_requests", static_cast<double>(waiting_queue_.size())},
        {"running_requests", static_cast<double>(running_batch_.size())},
        {"free_blocks", static_cast<double>(block_allocator_.free_count())},
        {"forward_steps", static_cast<double>(forward_steps_)},
        {"prefill_tokens", static_cast<double>(prefill_tokens_)},
        {"generated_tokens", static_cast<double>(generated_tokens_)},
        {"output_throughput", elapsed > 0.0 ? static_cast<double>(generated_tokens_) / elapsed : 0.0},
        {"admission_to_schedule_count", static_cast<double>(timing_metrics_.admission_to_schedule.count)},
        {"admission_to_schedule_mean_ms", timing_metrics_.admission_to_schedule.mean_ms()},
        {"admission_to_schedule_max_ms", timing_metrics_.admission_to_schedule.max_ms},
        {"schedule_round_count", static_cast<double>(timing_metrics_.schedule_round.count)},
        {"schedule_round_mean_ms", timing_metrics_.schedule_round.mean_ms()},
        {"schedule_round_max_ms", timing_metrics_.schedule_round.max_ms},
        {"input_build_mean_ms", timing_metrics_.input_build.mean_ms()},
    };
}

void NativeServingEngine::scheduler_loop() noexcept {
    try {
        for (;;) {
            bool woke_from_idle = false;
            {
                std::unique_lock<std::mutex> lock(scheduler_mutex_);
                woke_from_idle = waiting_queue_.empty() && running_batch_.empty();
                scheduler_cv_.wait(lock, [&] {
                    return stopping_ || !waiting_queue_.empty() || !running_batch_.empty();
                });
                if (stopping_) {
                    break;
                }
                if (woke_from_idle) {
                    previous_step_end_ = Clock::now();
                    last_log_time_ = previous_step_end_;
                    last_log_generated_tokens_ = generated_tokens_;
                    decode_steps_since_log_ = 0;
                }
            }

            const auto preparation_start = Clock::now();
            auto batch = get_next_batch_to_run();
            const auto schedule_end = Clock::now();
            if (batch.empty()) {
                std::this_thread::yield();
                continue;
            }
            auto input = BatchInputBuilder::build(batch, block_size_);
            const auto forward_start = Clock::now();
            {
                std::lock_guard<std::mutex> lock(scheduler_mutex_);
                timing_metrics_.schedule_round.record(milliseconds(schedule_end - preparation_start));
                timing_metrics_.input_build.record(milliseconds(forward_start - schedule_end));
            }
            const auto scheduling_gap = forward_start - previous_step_end_;
            auto output = forward(input);
            const auto forward_end = Clock::now();
            process_batch_result(
                batch,
                output,
                forward_start - preparation_start,
                forward_end - forward_start,
                scheduling_gap);
            previous_step_end_ = Clock::now();
        }
    } catch (...) {
        const auto failure = std::current_exception();
        {
            std::lock_guard<std::mutex> lock(scheduler_mutex_);
            scheduler_failure_ = failure;
            stopping_ = true;
        }
        event_cv_.notify_all();
        scheduler_cv_.notify_all();
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception &error) {
            spdlog::error("Native scheduler V2 stopped after failure: {}", error.what());
        } catch (...) {
            spdlog::error("Native scheduler V2 stopped after an unknown failure");
        }
    }
}

NativeServingEngine::Batch NativeServingEngine::get_next_batch_to_run() {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    finish_aborted_locked();

    Batch batch;
    batch.requests.reserve(max_batch_size_);
    for (const auto &request : running_batch_) {
        if (batch.requests.size() == max_batch_size_) {
            break;
        }
        const std::size_t total_length = request->total_length();
        if (!ensure_blocks_locked(request, total_length)) {
            break;
        }
        batch.requests.push_back(request);
        if (request->first_scheduled_at == Clock::time_point{}) {
            request->first_scheduled_at = Clock::now();
            timing_metrics_.admission_to_schedule.record(
                request->server_pre_submit_ms + milliseconds(request->first_scheduled_at - request->admitted_at));
        }
        ++batch.num_decode_requests;
        ++batch.input_token_count;
    }

    while (!waiting_queue_.empty() && batch.requests.size() < max_batch_size_) {
        const auto &request = waiting_queue_.front();
        const std::size_t prompt_length = request->prompt_token_ids.size();
        if (batch.input_token_count + prompt_length > max_num_batched_tokens_) {
            break;
        }
        if (!ensure_blocks_locked(request, prompt_length)) {
            break;
        }
        batch.input_token_count += prompt_length;
        batch.requests.push_back(request);
        if (request->first_scheduled_at == Clock::time_point{}) {
            request->first_scheduled_at = Clock::now();
            timing_metrics_.admission_to_schedule.record(
                request->server_pre_submit_ms + milliseconds(request->first_scheduled_at - request->admitted_at));
        }
        waiting_queue_.pop_front();
    }

    if (batch.empty() && !waiting_queue_.empty() && running_batch_.empty()) {
        throw std::runtime_error("Native scheduler V2 cannot allocate cache for the next request");
    }
    return batch;
}

void NativeServingEngine::process_batch_result(
    const Batch &batch,
    const engine::InferEngine::Output &output,
    Clock::duration preparation_time,
    Clock::duration forward_time,
    Clock::duration scheduling_gap) {
    if (!output.output_ids || output.output_ids->device().type() != runtime::Device::Type::kCpu
        || output.output_ids->dtype() != runtime::DataType::kInt64
        || output.output_ids->numel() != batch.requests.size()) {
        throw std::runtime_error("Native scheduler V2 received an invalid sampled-token output");
    }
    const auto *token_ids = reinterpret_cast<const std::int64_t *>(output.output_ids->data());

    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    ++forward_steps_;
    if (batch.has_prefill()) {
        prefill_tokens_ += batch.input_token_count - batch.num_decode_requests;
    }

    for (std::size_t row = 0; row < batch.requests.size(); ++row) {
        const auto &request = batch.requests[row];
        if (request->is_terminal()) {
            continue;
        }
        if (request->aborted.load(std::memory_order_relaxed)) {
            publish_event_locked(Event{
                request->request_id,
                -1,
                true,
                "abort",
                request->prompt_token_ids.size(),
                request->generated_token_ids.size()});
            retire_request_locked(request, true);
            continue;
        }

        const auto token_id = token_ids[row];
        request->num_computed_tokens = request->total_length();
        request->num_committed_tokens = request->num_computed_tokens;
        request->generated_token_ids.push_back(token_id);
        ++generated_tokens_;
        const bool hit_eos = !request->ignore_eos
                          && std::find(
                                 request->eos_token_ids.begin(),
                                 request->eos_token_ids.end(),
                                 token_id)
                                 != request->eos_token_ids.end();
        const bool hit_length = request->generated_token_ids.size() >= request->max_new_tokens;
        const bool finished = hit_eos || hit_length;
        const double admission_delay = request->first_schedule_reported
                                         ? -1.0
                                         : request->server_pre_submit_ms
                                               + milliseconds(request->first_scheduled_at - request->admitted_at);
        request->first_schedule_reported = true;
        publish_event_locked(Event{
            request->request_id,
            token_id,
            finished,
            hit_eos ? "stop" : (hit_length ? "length" : ""),
            request->prompt_token_ids.size(),
            request->generated_token_ids.size(),
            admission_delay});

        if (finished) {
            retire_request_locked(request);
        } else if (row >= batch.num_decode_requests) {
            request->status = Request::Status::kRunning;
            running_batch_.push_back(request);
        }
    }

    running_batch_.erase(
        std::remove_if(
            running_batch_.begin(),
            running_batch_.end(),
            [](const auto &request) { return request->is_terminal(); }),
        running_batch_.end());

    const double cache_usage = 1.0 - static_cast<double>(block_allocator_.free_count()) / static_cast<double>(num_blocks_);
    if (batch.has_prefill()) {
        const auto new_tokens = batch.input_token_count - batch.num_decode_requests;
        const double step_seconds = std::chrono::duration<double>(preparation_time + forward_time).count();
        spdlog::info(
            "V2 Prefill batch, #new-seq: {}, #new-token: {}, #cached-token: 0, "
            "token usage: {:.2f}, #running-req: {}, #queue-req: {}, "
            "input throughput: {:.2f} token/s, prepare: {:.3f} ms, "
            "forward: {:.3f} ms, scheduler gap: {:.3f} ms",
            batch.requests.size() - batch.num_decode_requests,
            new_tokens,
            cache_usage,
            running_batch_.size(),
            waiting_queue_.size(),
            step_seconds > 0.0 ? static_cast<double>(new_tokens) / step_seconds : 0.0,
            milliseconds(preparation_time),
            milliseconds(forward_time),
            milliseconds(scheduling_gap));
        last_log_time_ = Clock::now();
        last_log_generated_tokens_ = generated_tokens_;
        decode_steps_since_log_ = 0;
    } else if (++decode_steps_since_log_ >= 32 || running_batch_.empty()) {
        const auto now = Clock::now();
        const double log_seconds = std::chrono::duration<double>(now - last_log_time_).count();
        const auto interval_tokens = generated_tokens_ - last_log_generated_tokens_;
        spdlog::info(
            "V2 Decode batch, #running-req: {}, token usage: {:.2f}, "
            "gen throughput: {:.2f} token/s, #queue-req: {}, prepare: {:.3f} ms, "
            "forward: {:.3f} ms, scheduler gap: {:.3f} ms",
            running_batch_.size(),
            cache_usage,
            log_seconds > 0.0 ? static_cast<double>(interval_tokens) / log_seconds : 0.0,
            waiting_queue_.size(),
            milliseconds(preparation_time),
            milliseconds(forward_time),
            milliseconds(scheduling_gap));
        last_log_time_ = now;
        last_log_generated_tokens_ = generated_tokens_;
        decode_steps_since_log_ = 0;
    }
    event_cv_.notify_all();
}

bool NativeServingEngine::ensure_blocks_locked(
    const std::shared_ptr<Request> &request,
    std::size_t token_count) {
    const std::size_t required_blocks = (token_count + block_size_ - 1) / block_size_;
    if (required_blocks <= request->block_table.size()) {
        return true;
    }
    const std::size_t additional = required_blocks - request->block_table.size();
    auto reservation = block_allocator_.reserve(additional);
    if (!reservation.has_value()) {
        return false;
    }
    reservation->commit_into(request->block_table);
    return true;
}

void NativeServingEngine::retire_request_locked(const std::shared_ptr<Request> &request, bool aborted) {
    if (request->is_terminal()) {
        return;
    }
    request->status = aborted ? Request::Status::kAborted : Request::Status::kFinished;
    block_allocator_.release_all(request->block_table);
    requests_.erase(request->request_id);
}

void NativeServingEngine::finish_aborted_locked() {
    auto finish = [&](const std::shared_ptr<Request> &request) {
        publish_event_locked(Event{
            request->request_id,
            -1,
            true,
            "abort",
            request->prompt_token_ids.size(),
            request->generated_token_ids.size()});
        retire_request_locked(request, true);
    };

    for (auto iterator = waiting_queue_.begin(); iterator != waiting_queue_.end();) {
        if ((*iterator)->aborted.load(std::memory_order_relaxed)) {
            auto request = *iterator;
            iterator = waiting_queue_.erase(iterator);
            finish(request);
        } else {
            ++iterator;
        }
    }
    for (const auto &request : running_batch_) {
        if (request->aborted.load(std::memory_order_relaxed) && !request->is_terminal()) {
            finish(request);
        }
    }
    running_batch_.erase(
        std::remove_if(
            running_batch_.begin(),
            running_batch_.end(),
            [](const auto &request) { return request->is_terminal(); }),
        running_batch_.end());
}

void NativeServingEngine::publish_event_locked(Event event) {
    events_.push_back(std::move(event));
    event_cv_.notify_all();
}

void NativeServingEngine::rethrow_failure_locked() const {
    if (scheduler_failure_ != nullptr) {
        std::rethrow_exception(scheduler_failure_);
    }
}

} // namespace infinilm::v2
