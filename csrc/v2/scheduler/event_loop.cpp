#include "event_loop.hpp"
#include "../engine/batch_input_builder.hpp"
#include "../engine/completion_worker.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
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

void EventLoop::start() {
    std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
    scheduler_.rethrow_failure_locked();
    if (scheduler_.scheduler_started_) {
        return;
    }
    scheduler_.stopping_ = false;
    scheduler_.scheduler_started_ = true;
    scheduler_.scheduler_start_time_ = Clock::now();
    scheduler_.previous_step_end_ = scheduler_.scheduler_start_time_;
    scheduler_.last_log_time_ = scheduler_.scheduler_start_time_;
    scheduler_thread_ = std::thread(&EventLoop::run, this);
    spdlog::info(
        "Native scheduler V2 started: max_batch_size={}, max_prefill_tokens={}, "
        "paged_blocks={}, block_size={}",
        scheduler_.max_batch_size_,
        scheduler_.max_prefill_tokens_,
        scheduler_.num_blocks_,
        scheduler_.block_size_);
}

void EventLoop::close() {
    {
        std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
        if (!scheduler_.scheduler_started_) {
            return;
        }
        scheduler_.stopping_ = true;
    }
    if (steps_) {
        steps_->request_stop();
    }
    scheduler_.scheduler_cv_.notify_all();
    scheduler_.event_cv_.notify_all();
    if (scheduler_thread_.joinable()) {
        scheduler_thread_.join();
    }
    std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
    scheduler_.scheduler_started_ = false;
}

void EventLoop::run() noexcept {
    const bool trace = std::getenv("INFINILM_V2_TRACE_SCHEDULER") != nullptr;
    try {
        std::unique_ptr<CompletionWorker> completions;
        if (tickets_ && !replica_forward_) {
            completions = std::make_unique<CompletionWorker>();
        }
        engine::ExecutionHandle previous_handle;
        ScheduleBatch previous;
        BatchInputBuilder::PageSnapshot pages;
        auto attach = [&](auto &input, const ScheduleBatch &batch, const ScheduleBatch &source) {
            input.asynchronous = true;
            for (size_t i = 0; i < batch.num_decode_requests; ++i) {
                auto it = std::find(source.requests.begin(), source.requests.end(), batch.requests[i]);
                if (it == source.requests.end()) {
                    break;
                }
                input.source_rows.push_back(static_cast<size_t>(it - source.requests.begin()));
            }
            if (!input.source_rows.empty()) {
                input.previous = previous_handle;
            }
        };
        for (;;) {
            bool woke_from_idle = false;
            {
                std::unique_lock<std::mutex> lock(scheduler_.scheduler_mutex_);
                woke_from_idle = scheduler_.waiting_queue_.empty() && scheduler_.running_batch_.empty();
                scheduler_.scheduler_cv_.wait(lock, [&] {
                    return steps_ || scheduler_.stopping_ || !scheduler_.waiting_queue_.empty() || !scheduler_.running_batch_.empty();
                });
                if (scheduler_.stopping_) {
                    if (steps_) {
                        lock.unlock();
                        steps_->request_stop();
                        steps_->agree(std::vector<size_t>(scheduler_.dp_size_), false);
                    }
                    break;
                }
                if (woke_from_idle) {
                    scheduler_.previous_step_end_ = Clock::now();
                    scheduler_.last_log_time_ = scheduler_.previous_step_end_;
                    scheduler_.last_log_generated_tokens_ = scheduler_.generated_tokens_;
                    scheduler_.decode_steps_since_log_ = 0;
                }
            }

            auto preparation_start = Clock::now();
            auto batch = scheduler_.get_next_batch_to_run();
            auto schedule_end = Clock::now();
            if (batch.empty() && !steps_) {
                std::this_thread::yield();
                continue;
            }
            if (replica_forward_) {
                // A step spans all attention groups, including those with zero live requests.
                auto samples = replica_forward_(batch);
                if (steps_ && steps_->stopped()) {
                    std::lock_guard lock(scheduler_.scheduler_mutex_);
                    scheduler_.stopping_ = true;
                    scheduler_.event_cv_.notify_all();
                    spdlog::info("V2 DP coordinator: all nodes agreed to stop");
                    return;
                }
                if (batch.empty()) {
                    continue;
                }
                if (samples.ids.size() != batch.requests.size()) {
                    throw std::logic_error("invalid DP completion");
                }
                scheduler_.process_batch_result(batch, samples.ids.data(), schedule_end - preparation_start,
                                                Clock::now() - schedule_end, schedule_end - scheduler_.previous_step_end_, false, samples.scores);
                scheduler_.previous_step_end_ = Clock::now();
                continue;
            }
            auto input = BatchInputBuilder::build(batch, scheduler_.block_size_, tickets_ ? &pages : nullptr);
            if (tickets_) {
                attach(input, batch, previous);
            }
            auto forward_start = Clock::now();
            {
                std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
                scheduler_.timing_metrics_.schedule_round.record(milliseconds(schedule_end - preparation_start));
                scheduler_.timing_metrics_.input_build.record(milliseconds(forward_start - schedule_end));
            }
            auto scheduling_gap = forward_start - scheduler_.previous_step_end_;
            auto output = group_->submit(std::move(input));
            const auto forward_end = Clock::now();
            if (tickets_) {
                std::future<Clock::time_point> done;
                for (;;) {
                    if (done.valid()) {
                        // Submission may precede host completion. Report only the exposed gap.
                        scheduling_gap = std::max(Clock::duration::zero(), forward_start - done.get());
                    }
                    if (trace) {
                        spdlog::info("V2ROUND rows={} tokens={} decode={} end_ns={} plan_us={} build_us={}", batch.requests.size(), batch.input_token_count, batch.num_decode_requests, std::chrono::duration_cast<std::chrono::nanoseconds>(schedule_end.time_since_epoch()).count(), milliseconds(schedule_end - preparation_start) * 1000, milliseconds(forward_start - schedule_end) * 1000);
                    }
                    const auto next_start = Clock::now();
                    // Reserve no new pages ahead of completion. At most one
                    // already-owned decode position can be in flight per row.
                    bool ahead;
                    {
                        std::lock_guard lock(scheduler_.scheduler_mutex_);
                        const bool prefill = batch.has_prefill(), queued = !scheduler_.waiting_queue_.empty();
                        const bool incomplete = batch.num_decode_requests != scheduler_.running_batch_.size();
                        bool terminal = false, length = false, page = false;
                        for (size_t i = 0; i < batch.num_decode_requests; ++i) {
                            const auto &r = *batch.requests[i];
                            terminal |= r.is_terminal() || r.aborted.load();
                            length |= r.generated_token_ids.size() + 1 >= r.max_new_tokens;
                            page |= batch.ends[i] / scheduler_.block_size_ >= r.block_table.size();
                        }
                        auto &m = scheduler_.timing_metrics_;
                        ++m.ticket_rounds;
                        const auto &ticket = output;
                        if (ticket.piecewise_graph) {
                            ++(batch.num_decode_requests ? m.piecewise_mixed_steps : m.piecewise_prefill_steps);
                        }
                        if (ticket.padded_prefill_graph) {
                            ++(batch.num_decode_requests ? m.padded_mixed_steps : m.padded_prefill_steps);
                        }
                        if (ticket.full_graph || ticket.piecewise_graph) {
                            ++(prefill ? m.graph_extend_steps : m.graph_decode_steps);
                        }
                        m.decode_tokens += batch.num_decode_requests;
                        if (batch.provisional) {
                            m.ahead_tokens += batch.num_decode_requests;
                        }
                        m.table_hits += output.table_hits;
                        m.upload_bytes += output.upload_bytes;
                        m.prefill += prefill;
                        m.queued += queued;
                        m.incomplete += incomplete;
                        m.terminal += terminal;
                        m.length += length;
                        m.page += page;
                        m.stopping += scheduler_.stopping_;
                        ahead = scheduler_.cache_.supports_lookahead() && !(prefill || queued || incomplete || terminal || length || page || scheduler_.stopping_);
                    }
                    ScheduleBatch next;
                    engine::StepPlan next_input;
                    previous_handle = output.handle;
                    auto next_planned = next_start;
                    if (ahead) {
                        next = batch;
                        next.provisional = true;
                        for (auto &end : next.ends) {
                            ++end;
                        }
                        next_planned = Clock::now();
                        next_input = BatchInputBuilder::build(next, scheduler_.block_size_, &pages);
                        attach(next_input, next, batch);
                    }
                    done = completions->submit([this, batch, ahead, handle = output.handle, prep = forward_start - preparation_start, forward_start, scheduling_gap] {
                        auto samples = group_->collect(handle);
                        scheduler_.process_batch_result(batch, samples.ids.data(), prep, Clock::now() - forward_start, scheduling_gap, ahead, samples.scores);
                        return Clock::now();
                    });
                    previous = batch;
                    if (!ahead) {
                        done.get();
                        break;
                    }
                    batch = std::move(next);
                    input = std::move(next_input);
                    preparation_start = next_start;
                    schedule_end = next_planned;
                    forward_start = Clock::now();
                    {
                        std::lock_guard lock(scheduler_.scheduler_mutex_);
                        scheduler_.timing_metrics_.schedule_round.record(milliseconds(schedule_end - preparation_start));
                        scheduler_.timing_metrics_.input_build.record(milliseconds(forward_start - schedule_end));
                    }
                    output = group_->submit(std::move(input));
                }
                scheduler_.previous_step_end_ = Clock::now();
                continue;
            }
            const auto samples = group_->collect(output.handle);
            const auto *token_ids = samples.ids.data();

            scheduler_.process_batch_result(
                batch,
                token_ids,
                forward_start - preparation_start,
                forward_end - forward_start,
                scheduling_gap, false, samples.scores);
            if (trace) {
                spdlog::info("V2ROUND rows={} tokens={} decode={} end_ns={} plan_us={} build_us={}", batch.requests.size(), batch.input_token_count, batch.num_decode_requests, std::chrono::duration_cast<std::chrono::nanoseconds>(schedule_end.time_since_epoch()).count(), milliseconds(schedule_end - preparation_start) * 1000, milliseconds(forward_start - schedule_end) * 1000);
            }
            scheduler_.previous_step_end_ = Clock::now();
        }
    } catch (...) {
        if (steps_) {
            steps_->interrupt();
        }
        const auto failure = std::current_exception();
        {
            std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
            if (scheduler_.stopping_) {
                return;
            }
            scheduler_.scheduler_failure_ = failure;
            scheduler_.stopping_ = true;
        }
        scheduler_.event_cv_.notify_all();
        scheduler_.scheduler_cv_.notify_all();
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception &error) {
            spdlog::error("Native scheduler V2 stopped after failure: {}", error.what());
        } catch (...) {
            spdlog::error("Native scheduler V2 stopped after an unknown failure");
        }
    }
}

} // namespace infinilm::v2
