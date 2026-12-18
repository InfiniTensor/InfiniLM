#include "event_loop.hpp"
#include "../engine/batch_input_builder.hpp"
#include "../engine/completion_worker.hpp"
#include "../engine/execution_ticket.hpp"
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
        std::array<std::shared_ptr<ExecutionTicket>, 2> slots;
        std::unique_ptr<CompletionWorker> completions;
        if (tickets_ && !replica_forward_) {
            for (auto &slot : slots) {
                slot = std::make_shared<ExecutionTicket>(tp_size_);
            }
            completions = std::make_unique<CompletionWorker>();
        }
        size_t sequence = 0;
        ScheduleBatch previous;
        BatchInputBuilder::PageSnapshot pages;
        auto attach = [&](auto &input, const ScheduleBatch &batch, const ScheduleBatch &source) {
            auto ticket = slots[sequence++ % slots.size()];
            ticket->source_table = input.block_tables.value();
            ticket->source_rows.clear();
            for (size_t i = 0; i < batch.num_decode_requests; ++i) {
                auto it = std::find(source.requests.begin(), source.requests.end(), batch.requests[i]);
                if (it == source.requests.end()) {
                    break;
                }
                ticket->source_rows.push_back(static_cast<size_t>(it - source.requests.begin()));
            }
            input.v2_ticket = ticket;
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
                auto ids = replica_forward_(batch);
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
                if (ids.size() != batch.requests.size()) {
                    throw std::logic_error("invalid DP completion");
                }
                scheduler_.process_batch_result(batch, ids.data(), schedule_end - preparation_start,
                                                Clock::now() - schedule_end, schedule_end - scheduler_.previous_step_end_);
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
            auto output = forward_(input);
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
                        const auto &ticket = input.v2_ticket->ranks.front();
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
                        for (const auto &rank : input.v2_ticket->ranks) {
                            m.table_hits += rank.reused_table;
                            m.upload_bytes += rank.upload_bytes;
                        }
                        m.prefill += prefill;
                        m.queued += queued;
                        m.incomplete += incomplete;
                        m.terminal += terminal;
                        m.length += length;
                        m.page += page;
                        m.stopping += scheduler_.stopping_;
                        ahead = !(prefill || queued || incomplete || terminal || length || page || scheduler_.stopping_);
                    }
                    ScheduleBatch next;
                    engine::InferEngine::Input next_input;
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
                    done = completions->submit([this, batch, ahead, ticket = input.v2_ticket, ids = output.output_ids, prep = forward_start - preparation_start, forward_start, scheduling_gap] {
                        ticket->wait();
                        if (!ids || ids->numel() != batch.requests.size() || ids->dtype() != runtime::DataType::kInt64) {
                            throw std::logic_error("invalid V2 completion");
                        }
                        scheduler_.process_batch_result(batch, reinterpret_cast<const int64_t *>(ids->data()), prep, Clock::now() - forward_start, scheduling_gap, ahead);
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
                    output = forward_(input);
                }
                scheduler_.previous_step_end_ = Clock::now();
                continue;
            }
            if (!output.output_ids || output.output_ids->device().type() != runtime::Device::Type::kCpu
                || output.output_ids->dtype() != runtime::DataType::kInt64
                || output.output_ids->numel() != batch.requests.size()) {
                throw std::runtime_error("Native scheduler V2 received an invalid sampled-token output");
            }
            const auto *token_ids = reinterpret_cast<const std::int64_t *>(output.output_ids->data());

            scheduler_.process_batch_result(
                batch,
                token_ids,
                forward_start - preparation_start,
                forward_end - forward_start,
                scheduling_gap);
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
