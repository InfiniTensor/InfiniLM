#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

namespace infinilm::v2::engine {

// Node-major topology. Attention groups never cross the node boundary.
struct NodeConfig {
    size_t count{1};
    size_t rank{};
    std::string address;
    int port{};
    std::vector<int> step_peers;
};

// Owning host values only. A transport must not forward request addresses,
// tensor views, graph buffers or runtime events between address spaces.
struct ExecutionHandle {
    std::uint64_t sequence{};
};

struct StepPlan {
    std::vector<std::int64_t> input_ids, position_ids, slot_mapping;
    std::vector<std::int32_t> initial_states, final_states;
    std::vector<std::int32_t> past_lengths, total_lengths, input_offsets, cu_seqlens;
    std::vector<std::tuple<float, float, int>> sampling_rows;

    // An omitted table refers to the previously installed table of this version.
    std::uint64_t table_version{};
    std::size_t table_width{};
    std::vector<std::int32_t> pages;

    // A consecutive prefix of input tokens comes from the previous device result.
    ExecutionHandle previous;
    std::vector<std::size_t> source_rows;
    bool asynchronous{};
    std::vector<size_t> replica_tokens;
    bool global_has_prefill{};
};

struct Submission {
    ExecutionHandle handle;
    bool full_graph{}, piecewise_graph{}, padded_prefill_graph{};
    std::size_t table_hits{}, upload_bytes{};
};

struct ReplicaResults {
    std::vector<std::vector<int64_t>> ids;
    bool full_graph{};
};

// One scheduler submits in order. Its completion thread may collect the
// preceding step while the next step is being submitted.
class RankGroup {
public:
    virtual ~RankGroup() = default;
    virtual size_t replica_count() const = 0;
    virtual size_t decode_bucket(size_t rows) const = 0;
    virtual ReplicaResults run_replicas(std::vector<StepPlan> plans) = 0;
    virtual Submission submit(StepPlan plan) = 0;
    virtual std::vector<std::int64_t> collect(ExecutionHandle handle) = 0;
};

} // namespace infinilm::v2::engine
