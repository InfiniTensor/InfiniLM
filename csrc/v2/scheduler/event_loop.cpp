#include "event_loop.hpp"
#include "../engine/batch_input_builder.hpp"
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
        "Native scheduler V2 started: max_batch_size={}, max_batched_tokens={}, "
        "paged_blocks={}, block_size={}",
        scheduler_.max_batch_size_,
        scheduler_.max_num_batched_tokens_,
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
        for (;;) {
            bool woke_from_idle = false;
            {
                std::unique_lock<std::mutex> lock(scheduler_.scheduler_mutex_);
                woke_from_idle = scheduler_.waiting_queue_.empty() && scheduler_.running_batch_.empty();
                scheduler_.scheduler_cv_.wait(lock, [&] {
                    return scheduler_.stopping_ || !scheduler_.waiting_queue_.empty() || !scheduler_.running_batch_.empty();
                });
                if (scheduler_.stopping_) {
                    break;
                }
                if (woke_from_idle) {
                    scheduler_.previous_step_end_ = Clock::now();
                    scheduler_.last_log_time_ = scheduler_.previous_step_end_;
                    scheduler_.last_log_generated_tokens_ = scheduler_.generated_tokens_;
                    scheduler_.decode_steps_since_log_ = 0;
                }
            }

            const auto preparation_start = Clock::now();
            auto batch = scheduler_.get_next_batch_to_run();
            const auto schedule_end = Clock::now();
            if (batch.empty()) {
                std::this_thread::yield();
                continue;
            }
            auto input = BatchInputBuilder::build(batch, scheduler_.block_size_);
            const auto forward_start = Clock::now();
            {
                std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
                scheduler_.timing_metrics_.schedule_round.record(milliseconds(schedule_end - preparation_start));
                scheduler_.timing_metrics_.input_build.record(milliseconds(forward_start - schedule_end));
            }
            const auto scheduling_gap = forward_start - scheduler_.previous_step_end_;
            auto output = forward_(input);
            const auto forward_end = Clock::now();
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
        const auto failure = std::current_exception();
        {
            std::lock_guard<std::mutex> lock(scheduler_.scheduler_mutex_);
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
