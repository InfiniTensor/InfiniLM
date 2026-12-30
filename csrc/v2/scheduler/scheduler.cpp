#include "scheduler.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <random>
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

Scheduler::Scheduler(std::size_t blocks, std::size_t page_size, std::size_t max_batch, std::size_t budget, bool prefix_cache, const std::string &policy, std::size_t chunk_size, const std::vector<StateGroup> &groups, WorkspaceLimit workspace)
    : num_blocks_(blocks), block_size_(page_size), max_batch_size_(max_batch), max_prefill_tokens_(budget), cache_(blocks, page_size, prefix_cache, groups), policy_(policy), chunk_size_(chunk_size), workspace_(workspace) {
    if (!workspace.alignment || workspace.alignment > INT32_MAX) {
        throw std::invalid_argument("invalid V2 workspace alignment");
    }
    if (!blocks || !page_size || !max_batch || !budget) {
        throw std::invalid_argument("V2 scheduler requires positive cache and batch limits");
    }
}

void Scheduler::submit(
    std::string request_id,
    std::vector<std::int64_t> prompt_token_ids,
    std::size_t max_new_tokens,
    std::vector<std::int64_t> eos_token_ids,
    bool ignore_eos,
    float temperature,
    float top_p,
    int top_k,
    double server_pre_submit_ms, std::string cache_salt, std::optional<int64_t> seed, int top_logprobs, bool sampling_mask) {
    if (request_id.empty() || prompt_token_ids.empty()) {
        throw std::invalid_argument("request_id and prompt_token_ids must be nonempty");
    }
    if (max_new_tokens == 0 || max_new_tokens > INT32_MAX || prompt_token_ids.size() > INT32_MAX - max_new_tokens) {
        throw std::invalid_argument("request token limits exceed the V2 scheduler budget");
    }
    if (!std::isfinite(temperature) || temperature < 0.0f || !std::isfinite(top_p)
        || top_p < 0.0f || top_p > 1.0f || top_k <= 0 || !std::isfinite(server_pre_submit_ms)
        || server_pre_submit_ms < 0.0 || top_logprobs < -1 || top_logprobs > 256 || (sampling_mask && (top_logprobs < 0 || top_k > 256))) {
        throw std::invalid_argument("invalid sampling parameters");
    }
    const std::size_t maximum_blocks = 1 + (prompt_token_ids.size() + max_new_tokens - 2) / block_size_;
    if (workspace_.cells && workspace_.width(prompt_token_ids.size() + max_new_tokens - 1) > workspace_.cells) {
        throw std::invalid_argument("request exceeds single-sequence workspace");
    }

    auto request = std::make_shared<Request>();
    request->request_id = std::move(request_id);
    request->prompt_token_ids = std::move(prompt_token_ids);
    request->max_new_tokens = max_new_tokens;
    request->eos_token_ids = std::move(eos_token_ids);
    request->ignore_eos = ignore_eos;
    request->temperature = temperature;
    request->top_logprobs = top_logprobs;
    request->sampling_mask = sampling_mask;
    if (seed) {
        request->sampling_seed = uint64_t(*seed);
    } else if (temperature > 0 && top_k != 1 && top_p > 0) {
        thread_local std::mt19937_64 rng(std::random_device{}());
        request->sampling_seed = rng();
    }
    request->top_p = top_p;
    request->top_k = top_k;
    request->admitted_at = Clock::now();
    request->cache_salt = std::move(cache_salt);
    request->server_pre_submit_ms = server_pre_submit_ms;

    {
        std::lock_guard<std::mutex> lock(scheduler_mutex_);
        rethrow_failure_locked();
        if (!scheduler_started_ || stopping_) {
            throw std::logic_error("NativeServingEngine is not running");
        }
        if (maximum_blocks > num_blocks_) {
            throw std::invalid_argument("request maximum sequence length exceeds the paged cache");
        }
        if (!cache_.states().fits(request->prompt_token_ids.size() + max_new_tokens - 1)) {
            throw std::invalid_argument("request maximum sequence length exceeds a hybrid state pool");
        }
        if (requests_.count(request->request_id) != 0) {
            throw std::invalid_argument("duplicate native scheduler request ID");
        }
        if (dp_size_ > 1) {
            // KV pages live on one attention group throughout retraction and replay.
            request->replica = admissions_ % dp_size_;
            request->cache_salt = std::to_string(request->replica) + ":" + request->cache_salt;
        }
        request->admission_id = ++admissions_;
        requests_.emplace(request->request_id, request);
        waiting_queue_.push_back(std::move(request));
    }
    scheduler_cv_.notify_one();
}

bool Scheduler::abort(const std::string &request_id) {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    auto iterator = requests_.find(request_id);
    if (iterator == requests_.end()) {
        return false;
    }
    iterator->second->aborted.store(true, std::memory_order_relaxed);
    scheduler_cv_.notify_one();
    return true;
}

std::vector<Scheduler::Event>
Scheduler::poll(std::size_t max_events, std::size_t timeout_ms) {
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

std::unordered_map<std::string, double> Scheduler::stats() const {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    const double elapsed = scheduler_started_
                             ? std::chrono::duration<double>(Clock::now() - scheduler_start_time_).count()
                             : 0.0;
    return {
        {"waiting_requests", static_cast<double>(waiting_queue_.size())},
        {"preemptions", static_cast<double>(preemptions_)},
        {"capacity_deferrals", static_cast<double>(capacity_deferrals_)},
        {"workspace_deferrals", static_cast<double>(workspace_deferrals_)},
        {"workspace_peak_cells", static_cast<double>(workspace_peak_cells_)},
        {"workspace_max_cells", static_cast<double>(workspace_.cells)},
        {"running_requests", static_cast<double>(running_batch_.size())},
        {"free_blocks", static_cast<double>(cache_.free_count())},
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
        {"ticket_rounds", static_cast<double>(timing_metrics_.ticket_rounds)},
        {"ticket_decode_tokens", static_cast<double>(timing_metrics_.decode_tokens)},
        {"lookahead_submitted_tokens", static_cast<double>(timing_metrics_.ahead_tokens)},
        {"lookahead_blocked_prefill", static_cast<double>(timing_metrics_.prefill)},
        {"lookahead_blocked_queue", static_cast<double>(timing_metrics_.queued)},
        {"lookahead_blocked_partial_batch", static_cast<double>(timing_metrics_.incomplete)},
        {"lookahead_blocked_eos", 0.0}, // Kept for comparisons with the conservative ticket path.
        {"lookahead_discarded_tokens", static_cast<double>(timing_metrics_.discarded_ahead_tokens)},
        {"lookahead_blocked_terminal_or_abort", static_cast<double>(timing_metrics_.terminal)},
        {"lookahead_blocked_length", static_cast<double>(timing_metrics_.length)},
        {"lookahead_blocked_page", static_cast<double>(timing_metrics_.page)},
        {"lookahead_blocked_shutdown", static_cast<double>(timing_metrics_.stopping)},
        {"ticket_resident_table_hits", static_cast<double>(timing_metrics_.table_hits)},
        {"ticket_h2d_bytes", static_cast<double>(timing_metrics_.upload_bytes)},
        {"graph_decode_steps", static_cast<double>(timing_metrics_.graph_decode_steps)},
        {"graph_extend_steps", static_cast<double>(timing_metrics_.graph_extend_steps)},
        {"piecewise_prefill_steps", static_cast<double>(timing_metrics_.piecewise_prefill_steps)},
        {"padded_prefill_steps", static_cast<double>(timing_metrics_.padded_prefill_steps)},
        {"padded_mixed_steps", static_cast<double>(timing_metrics_.padded_mixed_steps)},
        {"piecewise_mixed_steps", static_cast<double>(timing_metrics_.piecewise_mixed_steps)},
    };
}

Scheduler::Batch Scheduler::get_next_batch_to_run() {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    finish_aborted_locked();

    Batch batch;
    batch.requests.reserve(max_batch_size_);
    auto retract = [this](const auto &victim) {
        cache_.release(*victim);
        victim->num_computed_tokens = victim->num_committed_tokens = 0;
        victim->status = Request::Status::kWaiting;
        ++preemptions_;
    };
    for (std::size_t i = 0; i < running_batch_.size(); ++i) {
        auto request = running_batch_[i];
        if (batch.requests.size() == max_batch_size_) {
            break;
        }
        const std::size_t total_length = request->total_length();
        bool ready = false;
        while (!(ready = cache_.extend(*request, total_length))) {
            // Release only rows outside the current plan, youngest decode first.
            if (running_batch_.size() > i + 1) {
                auto victim = running_batch_.back();
                running_batch_.pop_back();
                retract(victim);
                waiting_queue_.push_back(victim);
            } else if (!waiting_queue_.empty() && !waiting_queue_.front()->block_table.empty()) {
                retract(waiting_queue_.front());
            } else {
                break;
            }
        }
        if (!ready) {
            break;
        }
        batch.ends.push_back(total_length);
        batch.requests.push_back(request);
        if (request->first_scheduled_at == Clock::time_point{}) {
            request->first_scheduled_at = Clock::now();
            timing_metrics_.admission_to_schedule.record(
                request->server_pre_submit_ms + milliseconds(request->first_scheduled_at - request->admitted_at));
        }
        ++batch.num_decode_requests;
        ++batch.input_token_count;
    }

    // Match the logical promises made by StatePools for hybrid requests.
    // Even with EOS enabled, a short first chunk may grow to fill the pool.
    // Dense requests keep their existing fixed-length reservation policy.
    // The final sample is returned without a forward. A retracted row's
    // generated tokens are already part of its original output budget.
    const bool hybrid = !cache_.states().empty();
    auto growth = [&](const Request &r) -> std::size_t {
        if ((!hybrid && !r.ignore_eos) || cache_.prefix_enabled()) {
            return 0;
        }
        return 1 + (r.prompt_token_ids.size() + r.max_new_tokens - 2) / block_size_ - r.block_table.size();
    };
    std::size_t reserved = 0;
    std::size_t width = 0;
    auto horizon = [&](const Request &r) {
        return workspace_.width(r.prompt_token_ids.size() + r.max_new_tokens - 1);
    };
    if (!waiting_queue_.empty()) {
        for (const auto &row : running_batch_) {
            reserved += growth(*row);
            if (workspace_.cells) {
                width = std::max(width, horizon(*row));
            }
        }
    }
    while (!waiting_queue_.empty() && batch.requests.size() < max_batch_size_ && batch.input_token_count < max_prefill_tokens_) {
        auto it = policy_.next(waiting_queue_, cache_);
        auto request = *it;
        const bool fresh = request->block_table.empty();
        // Reserve through the last decode, before attaching any cache leases.
        // A partial prefill keeps its position ahead of fresh admissions.
        if (workspace_.cells) {
            width = std::max(width, horizon(*request));
            if (width > workspace_.cells / (batch.requests.size() + 1)) {
                ++workspace_deferrals_;
                break;
            }
        }
        if (fresh) {
            cache_.attach_prefix(*request);
        }
        const auto start = request->num_computed_tokens;
        const auto remaining = max_prefill_tokens_ - batch.input_token_count;
        auto count = request->total_length() - start;
        if (chunk_size_ != 0) {
            count = std::min({count, chunk_size_, remaining});
        }
        // With chunking off, admit the first prefill whole. Subsequent prompts
        // that meet or exceed the remaining budget wait intact for another step.
        const bool defer = chunk_size_ == 0 && batch.has_prefill() && count >= remaining;
        if (!defer && fresh && !cache_.prefix_enabled() && (hybrid || reserved || request->ignore_eos)) {
            const auto need = hybrid || request->ignore_eos ? growth(*request) : 1 + (start + count - 1) / block_size_;
            if (reserved + need > cache_.free_count()) {
                ++capacity_deferrals_;
                break;
            }
        }
        if (defer || !cache_.extend(*request, start + count)) {
            if (fresh) {
                cache_.release(*request);
                request->num_computed_tokens = request->num_committed_tokens = 0;
            }
            break;
        }
        if (fresh) {
            batch.cached_tokens += start;
        }
        batch.ends.push_back(start + count);
        if (workspace_.cells) {
            workspace_peak_cells_ = std::max(workspace_peak_cells_, width * batch.ends.size());
        }
        reserved += growth(*request);
        batch.input_token_count += count;
        batch.requests.push_back(request);
        if (request->first_scheduled_at == Clock::time_point{}) {
            request->first_scheduled_at = Clock::now();
            timing_metrics_.admission_to_schedule.record(
                request->server_pre_submit_ms + milliseconds(request->first_scheduled_at - request->admitted_at));
        }
        waiting_queue_.erase(it);
        if (batch.ends.back() < request->total_length()) {
            break;
        }
    }

    if (batch.empty() && !waiting_queue_.empty() && running_batch_.empty()) {
        throw std::runtime_error("Native scheduler V2 cannot allocate cache for the next request");
    }
    return batch;
}

void Scheduler::process_batch_result(
    const Batch &batch,
    const std::int64_t *token_ids,
    Clock::duration preparation_time,
    Clock::duration forward_time,
    Clock::duration scheduling_gap, bool has_successor, const std::vector<TokenScore> &scores) {
    std::lock_guard<std::mutex> lock(scheduler_mutex_);
    ++forward_steps_;
    if (batch.has_prefill()) {
        prefill_tokens_ += batch.input_token_count - batch.num_decode_requests;
    }

    for (std::size_t row = 0; row < batch.requests.size(); ++row) {
        const auto &request = batch.requests[row];
        if (request->is_terminal()) {
            // This event fences the last GPU access for the retired request.
            // Its external ID may already refer to an entirely new admission.
            if (!batch.provisional || has_successor || request->block_table.empty()) {
                throw std::logic_error("unexpected terminal row in V2 completion");
            }
            cache_.release(*request);
            ++timing_metrics_.discarded_ahead_tokens;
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
            timing_metrics_.discarded_ahead_tokens += batch.provisional;
            retire_request_locked(request, true, has_successor);
            continue;
        }

        const auto token_id = token_ids[row];
        request->num_computed_tokens = batch.ends[row];
        request->num_committed_tokens = request->num_computed_tokens;
        const bool is_prefill = row >= batch.num_decode_requests;
        if (is_prefill && request->num_computed_tokens < request->total_length()) {
            waiting_queue_.push_front(request);
            continue;
        }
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
        if (is_prefill || finished) {
            // Only completed inputs have KV; the sampled token and any in-flight
            // lookahead row are beyond num_committed_tokens.
            cache_.publish(*request);
        }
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
            admission_delay, request->top_logprobs >= 0 ? std::optional<TokenScore>(scores.at(row)) : std::nullopt});

        if (finished) {
            retire_request_locked(request, false, has_successor);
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

    const double cache_usage = 1.0 - static_cast<double>(cache_.free_count()) / static_cast<double>(num_blocks_);
    if (batch.has_prefill()) {
        const auto new_tokens = batch.input_token_count - batch.num_decode_requests;
        const double step_seconds = std::chrono::duration<double>(preparation_time + forward_time).count();
        spdlog::info(
            "V2 Prefill batch, #new-seq: {}, #new-token: {}, #cached-token: {}, "
            "token usage: {:.2f}, #running-req: {}, #queue-req: {}, "
            "input throughput: {:.2f} token/s, prepare: {:.3f} ms, "
            "forward: {:.3f} ms, scheduler gap: {:.3f} ms",
            batch.requests.size() - batch.num_decode_requests,
            new_tokens,
            batch.cached_tokens,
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

void Scheduler::retire_request_locked(const std::shared_ptr<Request> &request, bool aborted, bool defer_kv_release) {
    if (request->is_terminal()) {
        return;
    }
    request->status = aborted ? Request::Status::kAborted : Request::Status::kFinished;
    if (!defer_kv_release) {
        cache_.release(*request);
    }
    requests_.erase(request->request_id);
}

void Scheduler::finish_aborted_locked() {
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

void Scheduler::publish_event_locked(Event event) {
    events_.push_back(std::move(event));
    event_cv_.notify_all();
}

void Scheduler::rethrow_failure_locked() const {
    if (scheduler_failure_ != nullptr) {
        std::rethrow_exception(scheduler_failure_);
    }
}

} // namespace infinilm::v2
