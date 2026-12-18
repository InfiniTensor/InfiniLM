#pragma once

#include <infini/rt/reusable_memory_pool.h>

#include "runtime/context.hpp"

#include "execution/graph/graph_manager.hpp"

#include <cstdint>
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
#include <functional>
#endif
#include <infini/rt.h>
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
#include <vector>
#endif

namespace infinilm::runtime {
class Runtime : public std::enable_shared_from_this<Runtime> {
private:
    Device device_;
    bool owner_drain_fail_stop_{false};
    void drainBeforeHostCopyUnwind() noexcept;
    const uint64_t owner_generation_;
    infini::rt::runtime::Stream stream_ = nullptr;
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    infini::rt::runtime::Stream graph_aux_stream_ = nullptr;
    bool recording_parallel_region_{false};
#if defined(INFINILM_V4_FULL_INT8)
    std::weak_ptr<Memory> graph_aux_workspace_;
#endif
    infini::rt::runtime::Stream graph_extra_stream_ = nullptr;
    infini::rt::runtime::Stream recording_aux_stream_ = nullptr;
    std::vector<std::shared_ptr<Memory>> graph_aux_branch_allocations_;
    void recordGraphStreamDependency(infini::rt::runtime::Stream source,
                                     infini::rt::runtime::Stream target);
#endif
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    // A suballocation retains its backing block. The runtime holds no strong
    // reference because the block itself owns the runtime.
    std::weak_ptr<Memory> parameter_block_;
    size_t parameter_cursor_{0};
#endif
#if defined(INFINILM_V4_PACKED_INT4)
    std::weak_ptr<Memory> graph_aux_scratch_;
#endif
    std::unique_ptr<infini::rt::ReusableMemoryPool> device_memory_allocator_;
    std::unique_ptr<::infinilm::execution::graph::GraphManager> graph_manager_;

    void releaseDeviceMemory(std::byte *ptr) noexcept;
    void releaseDirectDeviceMemory(std::byte *ptr) noexcept;
    void syncStreamForCleanup() noexcept;

    Runtime(Device device);

public:
    static std::shared_ptr<Runtime> create(Device device);
    ~Runtime() noexcept;

    Runtime *activate();
    void assertOwnerThread() const;
    // Owner-thread, monotonic opt-in before dedicated job-host allocations.
    // Existing host-copy/sync failures require proven completion or fail-stop;
    // CCL submission failure terminates the entire host process, all engines included.
    void enableOwnerDrainFailStop();
    // Read only after assertOwnerThread(); not a cross-thread/provider capability.
    bool ownerDrainFailStopEnabled() const noexcept { return owner_drain_fail_stop_; }

    Device device() const;
    infini::rt::runtime::Stream stream() const;
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    infini::rt::runtime::Stream graphSubmissionStream() const;
    bool recordingParallelRegion() const;
    bool recordingAuxiliaryBranch() const { return recording_aux_stream_ != nullptr; }
    void recordGraphParallelBranches(const std::function<void()> &auxiliary,
                                     const std::function<void()> &primary, const std::function<void()> &extra = {});
#endif

    void syncStream();
    void syncDevice();
    void trimMemory();

    // LM graph budgeting: unique InfiniCore allocator blocks retained by any
    // live capture. Excludes driver-internal CUDA Graph allocations.
    size_t graphPinnedMemoryBytes();

    std::shared_ptr<Memory> allocateMemory(size_t size);
#if defined(INFINILM_V4_FULL_INT8)
    std::shared_ptr<Memory> auxiliaryWorkspace(size_t size);
#endif
    // Initial physical Parameter storage, tracked by the same owner/graph allocator.
    std::shared_ptr<Memory> allocateParameterMemory(size_t size);
    std::shared_ptr<Memory> allocatePinnedHostMemory(size_t size);
    std::shared_ptr<Memory> reinstantiateBlob(std::shared_ptr<Memory> blob);
    bool retainGraphMemory(const std::shared_ptr<Memory> &memory);

    void memcpyH2D(void *dst, const void *src, size_t size, bool async = true);
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    struct HostUpload {
        void *destination;
        const void *source;
        size_t size;
    };
    // The caller owns both endpoints until this synchronous batch returns.
    void memcpyH2DBatch(const std::vector<HostUpload> &uploads);
#endif
    void memcpyD2H(void *dst, const void *src, size_t size);
    void memcpyD2D(void *dst, const void *src, size_t size, bool async = true);

    void setDeviceMemory(void *ptr, int value, size_t count);
    void setDeviceMemoryAsync(void *ptr, int value, size_t count, infini::rt::runtime::Stream stream);

    // Graph
    ::infinilm::execution::graph::GraphManager::CaptureState graphCaptureState() const;
    bool isGraphRecording() const;
    void startGraphRecording(bool require_device_graph = false);
#if defined(INFINILM_V4_PACKED_INT4)
    std::shared_ptr<Memory> leaseGraphAuxScratch(size_t bytes);
#endif
    void addGraphOperator(std::shared_ptr<::infinilm::execution::graph::RecordedCall> op);
#if defined(INFINILM_V4_BLOCK_FP8)
    std::shared_ptr<::infinilm::execution::graph::Graph> stopGraphRecording(const infini::ops::HostInputLookup &host_input = {}, bool retain_intermediates = false);
#else
    std::shared_ptr<::infinilm::execution::graph::Graph> stopGraphRecording(const infini::ops::HostInputLookup &host_input = {});
#endif
    void cancelGraphRecording() noexcept;

    friend class ::infinilm::execution::graph::Graph;
};
} // namespace infinilm::runtime
