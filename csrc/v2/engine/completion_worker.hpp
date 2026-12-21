#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

namespace infinilm::v2 {
// Single producer with one outstanding task, always on the same thread.
template <class Result>
class SerialWorker {
    std::mutex mutex_;
    std::condition_variable ready_;
    std::packaged_task<Result()> job_;
    bool stop_ = false;
    std::thread thread_{[this] {
        for (;;) {
            std::packaged_task<Result()> work;
            {
                std::unique_lock lock(mutex_);
                ready_.wait(lock, [&] { return stop_ || job_.valid(); });
                if (!job_.valid()) {
                    return;
                }
                work = std::move(job_);
            }
            work();
        }
    }};

public:
    ~SerialWorker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        ready_.notify_one();
        thread_.join();
    }
    std::future<Result> submit(std::function<Result()> fn) {
        std::packaged_task<Result()> task(std::move(fn));
        auto done = task.get_future();
        {
            std::lock_guard lock(mutex_);
            if (job_.valid()) {
                throw std::logic_error("V2 worker already has a pending task");
            }
            job_ = std::move(task);
        }
        ready_.notify_one();
        return done;
    }
};
using CompletionWorker = SerialWorker<std::chrono::steady_clock::time_point>;
} // namespace infinilm::v2
