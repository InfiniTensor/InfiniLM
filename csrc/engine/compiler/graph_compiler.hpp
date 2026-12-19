#pragma once

#include "../../execution/graph/graph.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../models/infinilm_model.hpp"
#include "../rank_barrier.hpp"
#include "runtime/runtime.hpp"

#include <cstdio>
#include <cstdlib>
#include <exception>
#include <stdexcept>
#include <string_view>

namespace infinilm::engine {

class GraphRecordingGuard {
public:
#if defined(INFINILM_V4_BLOCK_FP8)
    explicit GraphRecordingGuard(infinilm::runtime::Runtime &runtime, bool require_device_graph = false)
#else
    explicit GraphRecordingGuard(infinilm::runtime::Runtime &runtime)
#endif
        : runtime_(runtime) {
        runtime_.assertOwnerThread();
        if (runtime_.isGraphRecording()) {
            throw std::runtime_error("graph compiler cannot nest Runtime recording");
        }
        const char *strict = std::getenv("INFINILM_REQUIRE_DEVICE_GRAPH");
        runtime_.startGraphRecording(
#if defined(INFINILM_V4_BLOCK_FP8)
            require_device_graph || (strict != nullptr && std::string_view(strict) == "1"));
#else
            strict != nullptr && std::string_view(strict) == "1");
#endif
        active_ = true;
    }

    ~GraphRecordingGuard() noexcept {
        if (active_) {
            runtime_.cancelGraphRecording();
        }
    }

    GraphRecordingGuard(const GraphRecordingGuard &) = delete;
    GraphRecordingGuard &operator=(const GraphRecordingGuard &) = delete;
    GraphRecordingGuard(GraphRecordingGuard &&) = delete;
    GraphRecordingGuard &operator=(GraphRecordingGuard &&) = delete;

#if defined(INFINILM_V4_BLOCK_FP8)
    std::shared_ptr<infinilm::execution::graph::Graph> finish(const infini::ops::HostInputLookup &host_input = {}, bool retain_intermediates = false) {
#else
    std::shared_ptr<infinilm::execution::graph::Graph> finish(const infini::ops::HostInputLookup &host_input = {}) {
#endif
        try {
#if defined(INFINILM_V4_BLOCK_FP8)
            auto graph = runtime_.stopGraphRecording(host_input, retain_intermediates);
#else
            auto graph = runtime_.stopGraphRecording(host_input);
#endif
            active_ = false;
            return graph;
        } catch (...) {
            auto error = std::current_exception();
            if (active_) {
                runtime_.cancelGraphRecording();
                active_ = false;
            }
            std::rethrow_exception(error);
        }
    }

private:
    infinilm::runtime::Runtime &runtime_;
    bool active_ = false;
};

class GraphCompiler {
public:
    using Compiled = std::tuple<
        std::shared_ptr<infinilm::execution::graph::Graph>,
        std::shared_ptr<InfinilmModel::Output>>;

    GraphCompiler(const std::shared_ptr<InfinilmModel> &model,
                  RankBarrier *barrier,
                  infinilm::runtime::Runtime &runtime,
                  infinilm::global_state::ForwardContext &forward_context)
        : model_(model), barrier_(barrier), runtime_(runtime),
          forward_context_(forward_context) {}
    virtual ~GraphCompiler() = default;

    virtual void compile() = 0;
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    // Optionally return the live input buffers owned by the selected graph.
    // A caller that uses inputs after replay must read those buffers, since
    // staging allocations can overlap the graph's recorded temporaries.
    virtual Compiled get_compiled(
        const InfinilmModel::Input &input,
        const infinilm::runtime::Tensor &host_input_offsets = {},
        InfinilmModel::Input *captured_inputs = nullptr)
        = 0;
#else
    virtual Compiled get_compiled(const InfinilmModel::Input &input) = 0;
#endif

protected:
    void skip_unavailable_prepare(const char *reason) const {
        const char *strict = std::getenv("INFINILM_REQUIRE_DEVICE_GRAPH");
        if (strict && std::string_view(strict) == "1") {
            throw std::runtime_error(reason);
        }
        std::fprintf(stderr, "Graph preparation skipped: %s\n", reason);
    }

    std::shared_ptr<InfinilmModel::Output> snapshot_output(const InfinilmModel::Output &output) {
        infinilm::runtime::Tensor graph_hidden_states;
        if (output.hidden_states) {
            graph_hidden_states = infinilm::execution::graph::GraphTensor(
                runtime_,
                output.hidden_states,
                infinilm::execution::graph::GraphTensor::SnapshotPolicy::kBlob);
        }
        return std::shared_ptr<InfinilmModel::Output>(
            new InfinilmModel::Output{
                infinilm::execution::graph::GraphTensor(
                    runtime_,
                    output.logits,
                    infinilm::execution::graph::GraphTensor::SnapshotPolicy::kBlob),
                graph_hidden_states});
    }

    std::shared_ptr<InfinilmModel::Output> resume_output(const InfinilmModel::Output &output) {
        infinilm::runtime::Tensor hidden_states;
        if (output.hidden_states) {
            hidden_states = output.hidden_states->resume_from_blob_(runtime_);
        }
        return std::shared_ptr<InfinilmModel::Output>(
            new InfinilmModel::Output{
                output.logits->resume_from_blob_(runtime_),
                hidden_states});
    }

    std::shared_ptr<InfinilmModel> model_;
    RankBarrier *barrier_;
    infinilm::runtime::Runtime &runtime_;
    infinilm::global_state::ForwardContext &forward_context_;
};

} // namespace infinilm::engine
