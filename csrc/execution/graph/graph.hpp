#pragma once

#include <capture_handle.h>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "runtime/tensor.hpp"

namespace infinilm::runtime {
class Runtime;
}

namespace infinilm::execution::graph {
// Forward declarations
class GraphManager;

class GraphTensor : public ::infinilm::runtime::Tensor {
public:
    enum class SnapshotPolicy {
        kRecordingAware,
        kBlob,
    };

    GraphTensor(::infinilm::runtime::Runtime &runtime, const ::infinilm::runtime::Tensor &);
    GraphTensor(::infinilm::runtime::Runtime &runtime, const ::infinilm::runtime::Tensor &, SnapshotPolicy policy);
};

class RecordedCall final {
public:
    explicit RecordedCall(std::function<void()> call,
                          bool device_graph_capture_safe,
                          bool explicit_host_replay = true)
        : RecordedCall([fn = std::move(call)](infini::ops::Handle &) { fn(); },
                       device_graph_capture_safe, explicit_host_replay) {}
    RecordedCall(std::function<void(infini::ops::Handle &)> call,
                 bool device_graph_capture_safe, bool explicit_host_replay,
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
                 std::function<bool(const infini::ops::HostInputLookup &)> prepare_capture = {},
                 size_t workspace_bytes = 0)
#else
                 std::function<bool(const infini::ops::HostInputLookup &)> prepare_capture = {})
#endif
        : call_(std::move(call)),
          device_graph_capture_safe_(device_graph_capture_safe),
          explicit_host_replay_(explicit_host_replay),
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
          prepare_capture_(std::move(prepare_capture)), workspace_bytes_(workspace_bytes) {
    }
#else
          prepare_capture_(std::move(prepare_capture)) {
    }
#endif

    void prepare_capture(const infini::ops::HostInputLookup &host_input) {
        if (prepare_capture_) {
            device_graph_capture_safe_ = prepare_capture_(host_input);
        }
    }

#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    size_t workspace_bytes() const { return workspace_bytes_; }
    void run(runtime::Memory *workspace = nullptr) const {
#else
    void run() const {
#endif
        infini::ops::Handle handle;
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
        set_workspace(handle, workspace);
#endif
        call_(handle);
    }
    // Only a device-qualified call reaches capture. Ordinary calls keep their base handle.
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    void capture(std::shared_ptr<infini::ops::CaptureHandle::Updates> &updates, runtime::Memory *workspace) const {
#else
    void capture(std::shared_ptr<infini::ops::CaptureHandle::Updates> &updates) const {
#endif
        if (!prepare_capture_) {
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
            run(workspace);
#else
            run();
#endif
            return;
        }
        if (!updates) {
            updates = std::make_shared<infini::ops::CaptureHandle::Updates>();
        }
        infini::ops::CaptureHandle handle{updates};
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
        set_workspace(handle, workspace);
#endif
        call_(handle);
    }
    bool is_device_graph_capture_safe() const {
        return device_graph_capture_safe_;
    }
    bool is_explicit_host_replay() const {
        return !device_graph_capture_safe_ && explicit_host_replay_;
    }

private:
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    void set_workspace(infini::ops::Handle &handle, runtime::Memory *workspace) const {
        if (workspace_bytes_ != 0) {
            handle.set_workspace(workspace->data());
            handle.set_workspace_size_in_bytes(workspace->size());
        }
    }

#endif
    std::function<void(infini::ops::Handle &)> call_;
    bool device_graph_capture_safe_;
    bool explicit_host_replay_;
    std::function<bool(const infini::ops::HostInputLookup &)> prepare_capture_;
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    size_t workspace_bytes_ = 0;
#endif
};

class Graph {
private:
    // Declared first so it outlives operators and all segment device graphs.
    std::shared_ptr<::infinilm::runtime::Runtime> runtime_lease_;
    std::shared_ptr<void> allocation_lease_;
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    std::shared_ptr<runtime::Memory> workspace_;
#endif

public:
    struct ExecutionReport {
        size_t operator_count = 0;
        size_t device_graph_segments = 0;
        size_t host_segments = 0;
        bool capture_attempted = false;
        std::string fallback_reason;
#if defined(INFINILM_V4_BLOCK_FP8)
        size_t eager_model_steps = 0;
#elif (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
        const char *mtp_graph_plan = nullptr;
        size_t mtp_packed_mhc_calls = 0;
        bool mtp_c128_state_only = false;
        size_t mtp_flashmla_schedules_prepared = 0;
#endif
    };

    Graph();
    ~Graph() noexcept;

    void run() const;
    ExecutionReport execution_report() const;

protected:
    void add_operator(std::shared_ptr<RecordedCall> op);
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    void allocate_workspace(runtime::Runtime &runtime);
#endif
    void instantiate(const infini::ops::HostInputLookup &host_input);
    std::vector<std::shared_ptr<RecordedCall>> op_list_;

    friend class GraphManager;

private:
    bool require_device_graph_ = false;
    mutable bool replay_failed_ = false; // Partial replay cannot be safely retried.
    std::thread::id owner_thread_;
    ExecutionReport execution_report_;
    void retain_runtime(std::shared_ptr<::infinilm::runtime::Runtime> runtime,
                        std::shared_ptr<void> allocation_lease);

    struct DeviceGraph;
    struct Segment {
        explicit Segment(bool capture_safe);
        ~Segment() noexcept;

#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
        void run(runtime::Memory *workspace) const;
#else
        void run() const;
#endif

        bool capture_safe;
        std::vector<std::shared_ptr<RecordedCall>> ops;
        std::unique_ptr<DeviceGraph> device_graph_;
    };
    std::vector<std::unique_ptr<Segment>> segments_;

    friend class ::infinilm::runtime::Runtime;
    friend class GraphManager;
};
} // namespace infinilm::execution::graph

#ifdef ENABLE_MUTUAL_AWARENESS
#include "execution/trace/op_trace.hpp"
#include "execution/trace/op_type_registry.hpp"

// Trace one op invocation into the global ring. Op type is resolved by
// stringified class name through `opTypeFromName`, so new graph ops are
// automatically discoverable without modifying the op header.
#define INFINILM_TRACE_OP(__OP_NAME__, __TRACE_TENSOR__)                             \
    do {                                                                             \
        auto __op_type = ::infinilm::execution::trace::opTypeFromName(#__OP_NAME__); \
        auto &&__trace_tensor = (__TRACE_TENSOR__);                                  \
        if (__trace_tensor) {                                                        \
            const auto &__trace_shape = __trace_tensor->shape();                     \
            const auto __trace_device = __trace_tensor->device();                    \
            ::infinilm::execution::trace::traceOp(                                   \
                __op_type,                                                           \
                __trace_shape.data(),                                                \
                __trace_shape.size(),                                                \
                static_cast<uint8_t>(__trace_tensor->dtype()),                       \
                static_cast<uint8_t>(__trace_device.type()),                         \
                static_cast<int8_t>(__trace_device.index()));                        \
        } else {                                                                     \
            ::infinilm::execution::trace::traceOp(__op_type, nullptr, 0, 0, 0, -1);  \
        }                                                                            \
    } while (0)
#else
#define INFINILM_TRACE_OP(__OP_NAME__, __TRACE_TENSOR__) ((void)0)
#endif
