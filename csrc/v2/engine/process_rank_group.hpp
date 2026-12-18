#pragma once
#include "../../cache/kv_cache.hpp"
#include "execution_ring.hpp"
#include "graph/capture_plan.hpp"
#include "rank_executor.hpp"
#include "rank_group.hpp"
#include <functional>

namespace infinilm::v2::engine {
// The launcher keeps both endpoints alive until the event loop is joined.
struct ProcessOptions {
    std::vector<std::pair<int, int>> sockets;
    double fraction{};
    size_t max_pages{};
};

class ProcessRankGroup final : public RankGroup {
public:
    ProcessRankGroup(const ProcessOptions &, const std::string &, const distributed::DistConfig &, runtime::Device::Type, const cache::PagedKVCacheConfig &, bool, backends::AttentionBackend, const GraphCaptureOptions &, size_t, const NodeConfig &);
    size_t pages() const { return pages_; }
    size_t replica_count() const override { return dp_; }
    size_t decode_bucket(size_t rows) const override;
    Submission submit(StepPlan plan) override;
    std::vector<int64_t> collect(ExecutionHandle handle) override;
    ReplicaResults run_replicas(std::vector<StepPlan> plans) override;

private:
    Submission dispatch(const StepPlan *plans);
    ReplicaResults retire(uint64_t sequence, const std::vector<size_t> &rows);
    std::vector<std::pair<int, int>> peers_;
    std::vector<size_t> buckets_;
    size_t dp_, tp_, pages_;
    uint64_t sequence_{};
    ExecutionRing<size_t> ring_;
};
using LoadRank = std::function<void(RankExecutor &, const std::string &, size_t, size_t)>;
void serve_rank(int command, int completion, const LoadRank &load);
} // namespace infinilm::v2::engine
