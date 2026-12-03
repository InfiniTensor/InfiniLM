#pragma once
#include "../engine/model_engine.hpp"
#include "scheduler.hpp"
#include <functional>
namespace infinilm::v2 {
class EventLoop {
public:
    using Forward = std::function<engine::InferEngine::Output(const engine::InferEngine::Input &)>;
    EventLoop(Scheduler &scheduler, Forward forward, bool tickets = false, size_t tp_size = 1)
        : scheduler_(scheduler), forward_(std::move(forward)), tickets_(tickets), tp_size_(tp_size) {}
    ~EventLoop() { close(); }
    void start();
    void close();

private:
    void run() noexcept;
    Scheduler &scheduler_;
    Forward forward_;
    bool tickets_;
    size_t tp_size_;
    std::thread scheduler_thread_;
};
} // namespace infinilm::v2
