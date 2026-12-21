#pragma once
#include "../engine/rank_group.hpp"
#include "scheduler.hpp"
#include "step_coordinator.hpp"
#include <functional>
#include <thread>
namespace infinilm::v2 {
class EventLoop {
public:
    EventLoop(Scheduler &scheduler, engine::RankGroup &group, bool tickets)
        : scheduler_(scheduler), group_(&group), tickets_(tickets) {}
    ~EventLoop() { close(); }
    using ReplicaForward = std::function<SampleBatch(const ScheduleBatch &)>;
    // Models with several state tables consume the leased batch directly.
    EventLoop(Scheduler &scheduler, ReplicaForward forward)
        : scheduler_(scheduler), group_(nullptr), replica_forward_(std::move(forward)), tickets_(false) {
        if (!replica_forward_) {
            throw std::invalid_argument("missing V2 batch executor");
        }
    }
    void set_replica_forward(ReplicaForward forward) {
        if (!forward && !group_) {
            throw std::invalid_argument("missing V2 rank group");
        }
        replica_forward_ = std::move(forward);
    }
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
    engine::RankGroup *group_;
    ReplicaForward replica_forward_;
    std::unique_ptr<StepCoordinator> steps_;
    bool tickets_;

    std::thread scheduler_thread_;
};
} // namespace infinilm::v2
