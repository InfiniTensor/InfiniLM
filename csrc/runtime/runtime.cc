#include "runtime.hpp"
#include "owner_drain_fail_stop.hpp"

#include "runtime/utils.hpp"

#include <infini/rt/device_guard.h>

#include <tuning.h>

#include <atomic>
#include <cstdint>
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
#include <cstdio>
#include <cstdlib>
#endif
#include <exception>
#include <limits>
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
#include <memory>
#endif
#include <stdexcept>

namespace infinilm::runtime {
namespace {

uint64_t allocateOwnerGeneration() noexcept {
    static std::atomic<uint64_t> next_generation{1};
    auto candidate = next_generation.load(std::memory_order_relaxed);
    for (;;) {
        // Never wrap the counter: even a concurrent allocation cannot reuse
        // generation 1 while another thread is terminating on exhaustion.
        if (candidate == 0 || candidate == std::numeric_limits<uint64_t>::max()) {
            std::terminate();
        }
        if (next_generation.compare_exchange_weak(
                candidate, candidate + 1, std::memory_order_relaxed,
                std::memory_order_relaxed)) {
            return candidate;
        }
    }
}

uint64_t currentOwnerGeneration() noexcept {
    static thread_local const uint64_t generation = allocateOwnerGeneration();
    return generation;
}

void initializeOperatorTuning() {
    // The InfiniOps Python bindings initialize tuning at import time; native
    // InfiniLM embedders do not import that module, so initialize it once here.
    static const bool initialized = [] {
        auto &manager = infini::ops::TuningManager::Instance();
        if (!manager.IsEnabled()) {
            manager.InitializeFromEnvironment();
        }
        return true;
    }();
    (void)initialized;
}

void warn_runtime_cleanup_failure(const char *operation, infini::rt::runtime::Error status) noexcept {
    if (status == infini::rt::runtime::kSuccess) {
        return;
    }
    try {
        spdlog::warn("{} failed during Runtime cleanup with error code {}",
                     operation,
                     static_cast<long long>(status));
    } catch (...) {
    }
}

void warn_runtime_cleanup_failure(const char *operation, const char *detail) noexcept {
    try {
        spdlog::warn("{} failed during Runtime cleanup: {}", operation, detail);
    } catch (...) {
    }
}

} // namespace

std::shared_ptr<Runtime> Runtime::create(Device device) {
    initializeOperatorTuning();
    if (device.index() < 0 || static_cast<size_t>(device.index()) >= context::getDeviceCount(device.type())) {
        throw std::invalid_argument("device index is unavailable for the requested backend");
    }
    infini::rt::DeviceGuard guard{device.type(), device.index(), true};
    return std::shared_ptr<Runtime>(new Runtime(device));
}

Runtime::Runtime(Device device) : device_(device), owner_generation_(currentOwnerGeneration()), graph_manager_(std::make_unique<::infinilm::execution::graph::GraphManager>()) {
    try {
        device_memory_allocator_ = std::make_unique<infini::rt::ReusableMemoryPool>(device);
        // Borrow the RT-owned execution stream. Pin leases retain its state;
        // Runtime never independently destroys this queue.
        stream_ = device_memory_allocator_->stream();
    } catch (...) {
        device_memory_allocator_.reset();
        stream_ = nullptr;
        throw;
    }
}
Runtime::~Runtime() noexcept {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index()};

    try {
        if (stream_ != nullptr) {
            const auto synchronize_status = infini::rt::runtime::StreamSynchronize(stream_);
            warn_runtime_cleanup_failure("synchronizing the runtime stream", synchronize_status);
        }
    } catch (const std::exception &error) {
        warn_runtime_cleanup_failure("synchronizing the runtime stream", error.what());
    } catch (...) {
        warn_runtime_cleanup_failure("synchronizing the runtime stream", "unknown error");
    }

    graph_manager_.reset();
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    if (graph_extra_stream_) {
        auto status = infini::rt::runtime::StreamDestroy(graph_extra_stream_);
        warn_runtime_cleanup_failure("destroying the extra graph stream", status);
    }
    if (graph_aux_stream_) {
        auto status = infini::rt::runtime::StreamDestroy(graph_aux_stream_);
        warn_runtime_cleanup_failure("destroying the graph auxiliary stream", status);
    }
#endif
    device_memory_allocator_.reset();
    stream_ = nullptr; // Pool state drains/frees/destroys after its last lease.
}

Runtime *Runtime::activate() {
    INFINILM_ASSERT(device_.type() != infini::rt::Device::Type::kCount);
    infini::rt::set_runtime_device_type(device_.type());
    INFINILM_CHECK_ERROR(infini::rt::runtime::SetDevice(device_.index()));
    return this;
}

void Runtime::assertOwnerThread() const {
    if (currentOwnerGeneration() != owner_generation_) {
        throw std::runtime_error("Runtime execution belongs to another worker thread");
    }
}

Device Runtime::device() const {
    return device_;
}

infini::rt::runtime::Stream Runtime::stream() const {
    return stream_;
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
}

infini::rt::runtime::Stream Runtime::graphSubmissionStream() const {
    return recording_aux_stream_ ? recording_aux_stream_ : stream_;
}

bool Runtime::recordingParallelRegion() const {
    return recording_parallel_region_;
}

void Runtime::recordGraphStreamDependency(infini::rt::runtime::Stream source,
                                          infini::rt::runtime::Stream target) {
    namespace rt = infini::rt::runtime;
    rt::Event event{};
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    // ACL_EVENT_SYNC uses the naturally reusable event path of torch_npu.
    constexpr unsigned int ascend_capture_event = 1;
    INFINILM_CHECK_ERROR(rt::EventCreateWithFlags(&event, ascend_capture_event));
#elif defined(INFINILM_V4_PACKED_INT4)
    INFINILM_CHECK_ERROR(rt::EventCreateWithFlags(&event, 2u));
#else
    INFINILM_CHECK_ERROR(rt::EventCreate(&event));
#endif
    auto keep_event = std::shared_ptr<void>(event, [device = device_](void *value) {
        infini::rt::DeviceGuard guard{device.type(), device.index()};
        warn_runtime_cleanup_failure("destroying a graph capture event", rt::EventDestroy(value));
    });
    addGraphOperator(std::make_shared<::infinilm::execution::graph::RecordedCall>(
        [source, target, keep_event = std::move(keep_event)] {
            INFINILM_CHECK_ERROR(rt::EventRecord(keep_event.get(), source));
            INFINILM_CHECK_ERROR(rt::StreamWaitEvent(target, keep_event.get(), 0));
        },
        true, false));
}

void Runtime::recordGraphParallelBranches(const std::function<void()> &auxiliary,
                                          const std::function<void()> &primary, const std::function<void()> &extra) {
    assertOwnerThread();
    if (!isGraphRecording() || recording_parallel_region_) {
        throw std::logic_error("parallel graph branches require an outer graph capture");
    }
    infini::rt::DeviceGuard guard{device_.type(), device_.index(), true};
#if defined(INFINILM_V4_PACKED_INT4) && defined(INFINIRT_HAS_CAPTURE_DEPENDENCIES)
    if (device_.type() == Device::Type::kIluvatar && !extra) {
        // Capture two independent paths with one stream. Both start at
        // the producer of the inputs. The next node depends on both tails.
        namespace rt = infini::rt::runtime;
        using Nodes = std::vector<void *>;
        auto branch = std::make_shared<Nodes>();
        auto read = [stream = stream_, branch]() {
            size_t count = 0;
            INFINILM_CHECK_ERROR(rt::StreamGetCaptureDependencies(stream, nullptr, &count));
            if (!count) {
                throw std::logic_error("parallel graph branches require an input dependency");
            }
            branch->resize(count);
            INFINILM_CHECK_ERROR(rt::StreamGetCaptureDependencies(stream, branch->data(), &count));
        };
        auto record = [&](std::function<void()> fn) {
            addGraphOperator(std::make_shared<::infinilm::execution::graph::RecordedCall>(
                std::move(fn), true, false));
        };
        recording_parallel_region_ = true;
        try {
            record(read);
            // Retain all auxiliary allocations to prevent memory reuse by
            // the primary branch, even though both record on one stream.
            recording_aux_stream_ = stream_;
            auxiliary();
            recording_aux_stream_ = nullptr;
            record([stream = stream_, branch, read] {
                auto inputs = *branch;
                read();
                INFINILM_CHECK_ERROR(rt::StreamUpdateCaptureDependencies(
                    stream, inputs.data(), inputs.size(), true));
            });
            primary();
            record([stream = stream_, branch] {
                INFINILM_CHECK_ERROR(rt::StreamUpdateCaptureDependencies(
                    stream, branch->data(), branch->size(), false));
            });
        } catch (...) {
            recording_aux_stream_ = nullptr;
            graph_aux_branch_allocations_.clear();
            recording_parallel_region_ = false;
            throw;
        }
        graph_aux_branch_allocations_.clear();
        recording_parallel_region_ = false;
        return;
    }
#endif
    if (!graph_aux_stream_) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::StreamCreate(&graph_aux_stream_));
    }
    if (extra && !graph_extra_stream_) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::StreamCreate(&graph_extra_stream_));
    }
    recording_parallel_region_ = true;
    try {
        recordGraphStreamDependency(stream_, graph_aux_stream_);
        // Both auxiliary streams only depend on the preceding primary work.
        // Their allocations stay live until all joins have been recorded.
        if (extra) {
            recordGraphStreamDependency(stream_, graph_extra_stream_);
            recording_aux_stream_ = graph_extra_stream_;
            extra();
        }
        recording_aux_stream_ = graph_aux_stream_;
        auxiliary();
        recording_aux_stream_ = nullptr;
        primary();
        recordGraphStreamDependency(graph_aux_stream_, stream_);
        if (extra) {
            recordGraphStreamDependency(graph_extra_stream_, stream_);
        }
        graph_aux_branch_allocations_.clear();
    } catch (...) {
        graph_aux_branch_allocations_.clear();
        recording_aux_stream_ = nullptr;
        recording_parallel_region_ = false;
        throw;
    }
    recording_parallel_region_ = false;
#endif
}

void Runtime::enableOwnerDrainFailStop() {
    assertOwnerThread();
    owner_drain_fail_stop_ = true;
}
void Runtime::drainBeforeHostCopyUnwind() noexcept {
    if (!owner_drain_fail_stop_) {
        return;
    }
    try {
        assertOwnerThread();
        infini::rt::DeviceGuard guard{device_.type(), device_.index(), true};
        const auto status = infini::rt::runtime::StreamSynchronize(stream());
        detail::require_proven_owner_drain(true, status == infini::rt::runtime::kSuccess);
    } catch (...) { detail::require_proven_owner_drain(true, false); }
}
void Runtime::syncStream() {
    try {
        infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
        const auto status = infini::rt::runtime::StreamSynchronize(stream());
        detail::require_proven_owner_drain(owner_drain_fail_stop_, status == infini::rt::runtime::kSuccess);
        INFINILM_CHECK_ERROR(status);
    } catch (...) {
        detail::require_proven_owner_drain(owner_drain_fail_stop_, false);
        throw;
    }
}

void Runtime::syncDevice() {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    INFINILM_CHECK_ERROR(infini::rt::runtime::DeviceSynchronize());
}

void Runtime::syncStreamForCleanup() noexcept {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index()};
    if (device_guard.active()) {
        try {
            if (stream_ != nullptr) {
                const auto synchronize_status = infini::rt::runtime::StreamSynchronize(stream_);
                warn_runtime_cleanup_failure("synchronizing the graph runtime stream", synchronize_status);
            }
        } catch (const std::exception &error) {
            warn_runtime_cleanup_failure("synchronizing the graph runtime stream", error.what());
        } catch (...) {
            warn_runtime_cleanup_failure("synchronizing the graph runtime stream", "unknown error");
        }
    }
}

void Runtime::trimMemory() {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    device_memory_allocator_->trim();
}

size_t Runtime::graphPinnedMemoryBytes() {
    assertOwnerThread();
    return device_memory_allocator_->pinned_bytes();
}

void Runtime::releaseDeviceMemory(std::byte *ptr) noexcept {
    bool release_is_safe = true;
    // Reuse on the owning worker remains ordered on this Runtime's stream.
    // A foreign thread must wait for already-submitted work before returning
    // the block to the pool; synchronizing the whole device is unnecessary.
    if (device_.type() != Device::Type::kCpu
        && currentOwnerGeneration() != owner_generation_) {
        infini::rt::DeviceGuard device_guard{device_.type(), device_.index()};
        if (device_guard.active()) {
            const auto status = infini::rt::runtime::StreamSynchronize(stream_);
            warn_runtime_cleanup_failure("synchronizing a foreign-thread allocation release", status);
            release_is_safe = status == infini::rt::runtime::kSuccess;
        } else {
            release_is_safe = false;
        }
    }

    if (release_is_safe) {
        try {
            device_memory_allocator_->deallocate(ptr);
        } catch (const std::exception &error) {
            warn_runtime_cleanup_failure("releasing device memory", error.what());
        } catch (...) {
            warn_runtime_cleanup_failure("releasing device memory", "unknown error");
        }
    }
}

void Runtime::releaseDirectDeviceMemory(std::byte *ptr) noexcept {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index()};
    if (!device_guard.active() || ptr == nullptr) {
        return;
    }
    try {
        const auto status = infini::rt::runtime::StreamSynchronize(stream_);
        warn_runtime_cleanup_failure("synchronizing direct device memory release", status);
        if (status != infini::rt::runtime::kSuccess) {
            return;
        }
        INFINILM_CHECK_ERROR(infini::rt::runtime::Free(ptr));
    } catch (const std::exception &error) {
        warn_runtime_cleanup_failure("releasing direct device memory", error.what());
    } catch (...) {
        warn_runtime_cleanup_failure("releasing direct device memory", "unknown error");
    }
}

std::shared_ptr<Memory> Runtime::allocateMemory(size_t size) {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    auto runtime = shared_from_this();
    std::byte *data_ptr = runtime->device_memory_allocator_->allocate(size);
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    std::shared_ptr<Memory> memory;
#endif
    try {
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
        memory = std::make_shared<Memory>(
#else
        return std::make_shared<Memory>(
#endif
            data_ptr, size, device_,
            [runtime](std::byte *p) { runtime->releaseDeviceMemory(p); },
            false, size > 0, runtime);
    } catch (...) {
        runtime->device_memory_allocator_->deallocate(data_ptr);
        throw;
    }
#if defined(INFINILM_V4_DYNAMIC_OFFSET) || defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
    if (size != 0 && currentOwnerGeneration() == owner_generation_ && recording_aux_stream_) {
        // Pinning preserves graph addresses but allows allocator reuse.
        // Hold auxiliary leases until the join is recorded so the primary
        // branch cannot reuse memory that it may access concurrently.
        graph_aux_branch_allocations_.push_back(memory);
    }
    return memory;
#endif
}

std::shared_ptr<Memory> Runtime::allocateParameterMemory(size_t size) {
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    // Coalesce medium-sized Ascend parameter tensors while leaving large
    // MoE banks, graph metadata and short-lived scalar allocations separate.
    constexpr size_t block_bytes = 128U << 20;
    constexpr size_t alignment = 512;
    constexpr size_t padding = 32;
    if (device_.type() == Device::Type::kAscend && size >= (64U << 10) && size <= (8U << 20)
        && currentOwnerGeneration() == owner_generation_
        && std::getenv("INFINILM_ASCEND_PARAMETER_BLOCKS") != nullptr) {
        auto block = parameter_block_.lock();
        if (!block || block->size() - parameter_cursor_ < size + padding + alignment - 1) {
            block = allocateParameterMemory(block_bytes);
            parameter_block_ = block;
            parameter_cursor_ = 0;
        }
        void *address = block->data() + parameter_cursor_;
        size_t available = block->size() - parameter_cursor_;
        if (!std::align(alignment, size + padding, address, available)) {
            throw std::bad_alloc();
        }
        auto slice = std::make_shared<Memory>(
            static_cast<std::byte *>(address), size, device_,
            [block](std::byte *) {}, false, false, shared_from_this());
        parameter_cursor_ = block->size() - available + size + padding;
        return slice;
    }
#endif
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    auto runtime = shared_from_this();
    void *raw_ptr = nullptr;
    INFINILM_CHECK_ERROR(infini::rt::runtime::Malloc(&raw_ptr, size));
    auto data_ptr = static_cast<std::byte *>(raw_ptr);
    try {
        return std::make_shared<Memory>(
            data_ptr, size, device_,
            [runtime](std::byte *p) { runtime->releaseDirectDeviceMemory(p); },
            false, false, runtime);
    } catch (...) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::Free(raw_ptr));
        throw;
    }
}

std::shared_ptr<Memory> Runtime::allocatePinnedHostMemory(size_t size) {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    if (device_.type() == Device::Type::kCpu) {
        spdlog::warn("For CPU devices, pinned memory is not supported, falling back to regular host memory");
        return allocateMemory(size);
    }
    auto runtime = shared_from_this();
    void *data_ptr = nullptr;
    if (size != 0) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::MallocHost(&data_ptr, size));
    }
    try {
        return std::make_shared<Memory>(
            static_cast<std::byte *>(data_ptr), size, Device{Device::Type::kCpu},
            [runtime](std::byte *p) {
                infini::rt::DeviceGuard guard{runtime->device_.type(), runtime->device_.index()};
                if (!guard.active() || p == nullptr) {
                    return;
                }
                try {
                    INFINILM_CHECK_ERROR(infini::rt::runtime::FreeHost(p));
                } catch (const std::exception &error) {
                    warn_runtime_cleanup_failure("releasing pinned host memory", error.what());
                } catch (...) {
                    warn_runtime_cleanup_failure("releasing pinned host memory", "unknown error");
                }
            },
            true, false, runtime);
    } catch (...) {
        if (data_ptr != nullptr) {
            INFINILM_CHECK_ERROR(infini::rt::runtime::FreeHost(data_ptr));
        }
        throw;
    }
}

std::shared_ptr<Memory> Runtime::reinstantiateBlob(std::shared_ptr<Memory> blob) {
    assertOwnerThread();
    if (!blob || blob->device() != device_) {
        throw std::invalid_argument("graph blob belongs to another runtime device");
    }
    auto runtime = shared_from_this();
    auto ptr = blob->data();
    // Every resumed view has its own logical span. The allocator's Block
    // use_count is the shared physical lease, incremented once per view and
    // decremented once by that view's Memory deleter.
    const auto block_size = device_memory_allocator_->retain_allocation(ptr);
    try {
        if (blob->size() > block_size) {
            throw std::out_of_range("graph blob exceeds its allocator block");
        }
        return std::make_shared<Memory>(
            ptr, blob->size(), device_,
            [runtime](std::byte *p) { runtime->releaseDeviceMemory(p); },
            false, true, runtime);
    } catch (...) {
        runtime->releaseDeviceMemory(ptr);
        throw;
    }
}

bool Runtime::retainGraphMemory(const std::shared_ptr<Memory> &memory) {
    assertOwnerThread();
    if (!memory || memory->device() != device_) {
        throw std::runtime_error(
            "graph capture cannot retain memory from a different device");
    }
    return device_memory_allocator_->retain_for_capture(memory->data());
}

void Runtime::memcpyH2D(void *dst, const void *src, size_t size, bool async) {
    try {
        infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
        if (device_.type() == Device::Type::kCpu) {
            INFINILM_CHECK_ERROR(infini::rt::runtime::Memcpy(dst, src, size, infini::rt::runtime::kMemcpyHostToDevice));
            return;
        }

        const auto current_stream = stream();
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        auto h2d_status = infini::rt::runtime::MemcpyAsync(
            dst, src, size, infini::rt::runtime::kMemcpyHostToDevice, current_stream);
        if (h2d_status != infini::rt::runtime::kSuccess) {
            std::fprintf(stderr, "H2D_FAIL size=%zu dst=%p src=%p async=%d stream=%p status=%d\n",
                         size, dst, src, static_cast<int>(async),
                         static_cast<void *>(current_stream),
                         static_cast<int>(h2d_status));
        }
        INFINILM_CHECK_ERROR(h2d_status);
#else
        INFINILM_CHECK_ERROR(
            infini::rt::runtime::MemcpyAsync(dst, src, size, infini::rt::runtime::kMemcpyHostToDevice, current_stream));
#endif
        if (!async) {
            syncStream();
        }
    } catch (...) {
        drainBeforeHostCopyUnwind(); // before deep host buffer destructors
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        throw;
    }
}

void Runtime::memcpyH2DBatch(const std::vector<HostUpload> &uploads) {
    assertOwnerThread();
    if (uploads.empty()) {
        return;
    }
    try {
        for (const auto &upload : uploads) {
            memcpyH2D(upload.destination, upload.source, upload.size, /*async=*/true);
        }
        if (device_.type() != Device::Type::kCpu) {
            syncStream();
        }
    } catch (...) {
        drainBeforeHostCopyUnwind();
#endif
        throw;
    }
}

void Runtime::memcpyD2H(void *dst, const void *src, size_t size) {
    try {
        infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
        if (device_.type() == Device::Type::kCpu) {
            INFINILM_CHECK_ERROR(infini::rt::runtime::Memcpy(dst, src, size, infini::rt::runtime::kMemcpyDeviceToHost));
            return;
        }

        const auto current_stream = stream();
        INFINILM_CHECK_ERROR(
            infini::rt::runtime::MemcpyAsync(dst, src, size, infini::rt::runtime::kMemcpyDeviceToHost, current_stream));
        syncStream();
    } catch (...) {
        drainBeforeHostCopyUnwind(); // before deep host buffer destructors
        throw;
    }
}

void Runtime::memcpyD2D(void *dst, const void *src, size_t size, bool async) {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    if (device_.type() == Device::Type::kCpu) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::Memcpy(dst, src, size, infini::rt::runtime::kMemcpyDeviceToDevice));
        return;
    }

    const auto current_stream = stream();
    INFINILM_CHECK_ERROR(
        infini::rt::runtime::MemcpyAsync(dst, src, size, infini::rt::runtime::kMemcpyDeviceToDevice, current_stream));
    if (!async) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::StreamSynchronize(current_stream));
    }
}

void Runtime::setDeviceMemory(void *ptr, int value, size_t count) {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    if (device_.type() == Device::Type::kCpu) {
        INFINILM_CHECK_ERROR(infini::rt::runtime::Memset(ptr, value, count));
        return;
    }

    const auto current_stream = stream();
    INFINILM_CHECK_ERROR(infini::rt::runtime::MemsetAsync(ptr, value, count, current_stream));
    INFINILM_CHECK_ERROR(infini::rt::runtime::StreamSynchronize(current_stream));
}

void Runtime::setDeviceMemoryAsync(void *ptr, int value, size_t count, infini::rt::runtime::Stream stream) {
    infini::rt::DeviceGuard device_guard{device_.type(), device_.index(), true};
    if (device_.type() != Device::Type::kCpu) {
        if (stream == nullptr) {
            stream = this->stream();
        }
        INFINILM_CHECK_ERROR(infini::rt::runtime::MemsetAsync(ptr, value, count, stream));
    } else {
        INFINILM_CHECK_ERROR(infini::rt::runtime::Memset(ptr, value, count));
    }
}

::infinilm::execution::graph::GraphManager::CaptureState Runtime::graphCaptureState() const {
    return graph_manager_->capture_state();
}

#if defined(INFINILM_V4_PACKED_INT4)
// The two-branch capture joins before the next fork. Only the ordered
// auxiliary side can reuse this lease. Recorded calls retain its storage.
std::shared_ptr<Memory> Runtime::leaseGraphAuxScratch(size_t bytes) {
    assertOwnerThread();
    if (!isGraphRecording() || !recordingAuxiliaryBranch() || graphSubmissionStream() != stream_) {
        throw std::logic_error("expected a single-stream auxiliary graph branch");
    }
    auto lease = graph_aux_scratch_.lock();
    if (!lease || lease->size() < bytes) {
        lease = allocateMemory(bytes);
        graph_aux_scratch_ = lease;
    }
    return lease;
}
#endif

bool Runtime::isGraphRecording() const {
    return graph_manager_->is_recording();
}

#if defined(INFINILM_V4_FULL_INT8)
// Recorded operators keep the buffer alive. Reuse is safe only on the
// same stream, and only within the current graph.
std::shared_ptr<Memory> Runtime::auxiliaryWorkspace(size_t size) {
    if (recording_aux_stream_ != graph_aux_stream_ || !recording_aux_stream_) {
        return allocateMemory(size);
    }
    auto memory = graph_aux_workspace_.lock();
    if (!memory || memory->size() < size) {
        memory = allocateMemory(size);
        graph_aux_workspace_ = memory;
    }
    return memory;
}
#endif

void Runtime::startGraphRecording(bool require_device_graph) {
#if defined(INFINILM_V4_FULL_INT8)
    graph_aux_workspace_.reset();
#endif
    graph_manager_->start_recording(require_device_graph);
#if defined(INFINILM_V4_PACKED_INT4)
    graph_aux_scratch_.reset();
#endif
    try {
        device_memory_allocator_->begin_pin_mode();
    } catch (...) {
        graph_manager_->cancel_recording();
        throw;
    }
}

void Runtime::addGraphOperator(std::shared_ptr<::infinilm::execution::graph::RecordedCall> op) {
    return graph_manager_->add_operator(op);
}

#if defined(INFINILM_V4_BLOCK_FP8)
std::shared_ptr<::infinilm::execution::graph::Graph> Runtime::stopGraphRecording(const infini::ops::HostInputLookup &host_input, bool retain_intermediates) {
#else
std::shared_ptr<::infinilm::execution::graph::Graph> Runtime::stopGraphRecording(const infini::ops::HostInputLookup &host_input) {
#endif
    if (!graph_manager_->is_recording()) {
        return graph_manager_->stop_recording();
    }

    std::shared_ptr<::infinilm::execution::graph::Graph> graph;
    try {
        graph = graph_manager_->stop_recording();
#if defined(INFINILM_V4_FULL_INT8) || defined(INFINILM_V4_PACKED_INT4)
        graph->allocate_workspace(*this);
#endif
    } catch (...) {
        const auto original_error = std::current_exception();
        try {
            device_memory_allocator_->cancel_pin_mode();
        } catch (...) {
        }
        graph_manager_->finish_recording();
        std::rethrow_exception(original_error);
    }

#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    if (std::getenv("INFINILM_LOG_GRAPH_LOOKUP") != nullptr) {
        std::fprintf(stderr, "V4_STOP_GRAPH_RETURNED\n");
    }
#endif
    std::shared_ptr<infini::rt::ReusableMemoryPool::PinLease> allocation_lease;
    try {
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
        if (std::getenv("INFINILM_LOG_GRAPH_LOOKUP") != nullptr) {
            std::fprintf(stderr, "V4_COMMIT_PIN_BEGIN\n");
        }
#endif
        allocation_lease = device_memory_allocator_->commit_pin_mode();
#if defined(INFINILM_V4_BLOCK_FP8)
        if (retain_intermediates) {
            allocation_lease->retain_allocations();
        }
#elif defined(INFINILM_V4_DYNAMIC_OFFSET)
        if (std::getenv("INFINILM_LOG_GRAPH_LOOKUP") != nullptr) {
            std::fprintf(stderr, "V4_COMMIT_PIN_END\n");
        }
#endif
    } catch (...) {
        const auto original_error = std::current_exception();
        try {
            device_memory_allocator_->cancel_pin_mode();
        } catch (...) {
        }
        graph_manager_->finish_recording();
        std::rethrow_exception(original_error);
    }
    graph->retain_runtime(shared_from_this(), std::move(allocation_lease));
    try {
        graph->instantiate(host_input);
    } catch (...) {
        graph_manager_->finish_recording();
        throw;
    }
    graph_manager_->finish_recording();
    return graph;
}

void Runtime::cancelGraphRecording() noexcept {
    try {
        graph_manager_->cancel_recording();
    } catch (const std::exception &error) {
        warn_runtime_cleanup_failure("canceling graph recording", error.what());
    } catch (...) {
        warn_runtime_cleanup_failure("canceling graph recording", "unknown error");
    }
    try {
        device_memory_allocator_->cancel_pin_mode();
    } catch (const std::exception &error) {
        warn_runtime_cleanup_failure("rolling back graph allocations", error.what());
    } catch (...) {
        warn_runtime_cleanup_failure("rolling back graph allocations", "unknown error");
    }
}

} // namespace infinilm::runtime
