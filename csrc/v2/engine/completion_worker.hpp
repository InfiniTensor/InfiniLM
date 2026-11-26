#pragma once

#include <chrono>
#include <condition_variable>
#include <functional>
#include <future>
#include <mutex>
#include <thread>

namespace infinilm::v2 {
// One outstanding completion. The future releases scheduler state to the
// planning thread only after the event was observed and results committed.
class CompletionWorker {
    std::mutex mutex_;
    std::condition_variable ready_;
    using Timestamp = std::chrono::steady_clock::time_point;
    std::packaged_task<Timestamp()> job_;
    bool stop_ = false;
    std::thread thread_{[this] {
        for (;;) {
            std::packaged_task<Timestamp()> work;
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
    ~CompletionWorker() {
        {
            std::lock_guard lock(mutex_);
            stop_ = true;
        }
        ready_.notify_one();
        thread_.join();
    }
    std::future<Timestamp> submit(std::function<Timestamp()> fn) {
        std::packaged_task<Timestamp()> task(std::move(fn));
        auto done = task.get_future();
        {
            std::lock_guard lock(mutex_);
            job_ = std::move(task);
        }
        ready_.notify_one();
        return done;
    }
};
} // namespace infinilm::v2
