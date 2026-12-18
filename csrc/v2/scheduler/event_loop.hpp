#pragma once
#include "../engine/model_engine.hpp"
#include "scheduler.hpp"
#include "step_coordinator.hpp"
#include <functional>
namespace infinilm::v2 {
class EventLoop {
public:
    using Forward = std::function<engine::InferEngine::Output(const engine::InferEngine::Input &)>;
    EventLoop(Scheduler &scheduler, Forward forward, bool tickets = false, size_t tp_size = 1)
        : scheduler_(scheduler), forward_(std::move(forward)), tickets_(tickets), tp_size_(tp_size) {}
    ~EventLoop() { close(); }
    using ReplicaForward = std::function<std::vector<int64_t>(const ScheduleBatch &)>;
    void set_replica_forward(ReplicaForward forward) { replica_forward_ = std::move(forward); }
    void connect_nodes(const engine::NodeConfig &nodes, size_t groups) {
        steps_ = std::make_unique<StepCoordinator>(nodes.count, nodes.rank, groups, nodes.step_peers);
    }
    StepCoordinator *steps() { return steps_.get(); }
    void notify_submission() {
        if (steps_) {
            steps_->notify();
        }
    }
    void start();
    void close();

private:
    void run() noexcept;
    Scheduler &scheduler_;
    Forward forward_;
    ReplicaForward replica_forward_;
    std::unique_ptr<StepCoordinator> steps_;
    bool tickets_;
    size_t tp_size_;
    std::thread scheduler_thread_;
};
} // namespace infinilm::v2
