#pragma once
#include "../cache/moore_decode.hpp"

#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#include <infini/ops.h>
#include <infini/rt/device_guard.h>
#include <tuning.h>

#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace infinilm::execution {

enum class RecordingPolicy { AllowHostReplay,
                             DeviceOnly,
                             HostOnly };

namespace detail {

// Ops owns instance caching and the required size. Submission supplies storage
// whose Runtime lease releases it in stream order.
class RuntimeWorkspaceHandle final : public infini::ops::Handle {
public:
    explicit RuntimeWorkspaceHandle(infinilm::runtime::Runtime &runtime) : runtime_(runtime) {
        runtime_.assertOwnerThread();
        set_stream(runtime_.stream());
    }

    WorkspaceLease acquire_workspace(std::size_t bytes) const override {
        if (!bytes) {
            return {};
        }
        auto memory = runtime_.allocateMemory(bytes);
        return {std::shared_ptr<void>(memory, memory->data()), memory->size()};
    }

    // Cached Ops instances retain submission fields, not a Runtime callback.
    std::unique_ptr<infini::ops::Handle> Clone() const override {
        return std::make_unique<infini::ops::Handle>(*this);
    }

private:
    infinilm::runtime::Runtime &runtime_;
};

template <class T>
void check_owner(infinilm::runtime::Runtime &, const T &);

inline void check_owner(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor) {
    if (!tensor || tensor->device() != runtime.device()) {
        throw std::invalid_argument("Ops submission requires tensors on the owning Runtime device");
    }
}
template <class T>
void check_owner(infinilm::runtime::Runtime &runtime, const std::optional<T> &tensor) {
    if (tensor) {
        check_owner(runtime, *tensor);
    }
}
template <class T>
void check_owner(infinilm::runtime::Runtime &runtime, const std::vector<T> &tensors) {
    for (const auto &tensor : tensors) {
        check_owner(runtime, tensor);
    }
}
template <class T>
void check_owner(infinilm::runtime::Runtime &runtime, const T &value) {
    if constexpr (std::is_base_of_v<infinilm::runtime::Tensor, T>) {
        check_owner(runtime, static_cast<const infinilm::runtime::Tensor &>(value));
    }
}

inline auto view(const infinilm::runtime::Tensor &tensor) {
    return infini::ops::Tensor(const_cast<std::byte *>(tensor->data()),
                               tensor->shape(), tensor->dtype(), tensor->device(),
                               tensor->strides());
}
inline auto view(const infinilm::execution::graph::GraphTensor &tensor) {
    return view(static_cast<const infinilm::runtime::Tensor &>(tensor));
}
template <class T>
auto view(const T &value) {
    if constexpr (std::is_base_of_v<infinilm::runtime::Tensor, T>) {
        return view(static_cast<const infinilm::runtime::Tensor &>(value));
    } else {
        return value;
    }
}
template <class Tensor>
auto view(const std::optional<Tensor> &tensor) {
    using View = decltype(view(*tensor));
    return tensor ? std::optional<View>{view(*tensor)} : std::optional<View>{};
}
template <class Tensor>
auto view(const std::vector<Tensor> &tensors) {
    using View = decltype(view(std::declval<const Tensor &>()));
    std::vector<View> result;
    result.reserve(tensors.size());
    for (const auto &tensor : tensors) {
        result.push_back(view(tensor));
    }
    return result;
}

inline auto snapshot(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &tensor) {
    return infinilm::execution::graph::GraphTensor{runtime, tensor};
}
template <class T>
auto snapshot(infinilm::runtime::Runtime &runtime, const T &value) {
    if constexpr (std::is_base_of_v<infinilm::runtime::Tensor, T>) {
        return snapshot(runtime, static_cast<const infinilm::runtime::Tensor &>(value));
    } else {
        return value;
    }
}
template <class T>
auto snapshot(infinilm::runtime::Runtime &runtime, const std::optional<T> &tensor) {
    using Snapshot = decltype(snapshot(runtime, *tensor));
    return tensor ? std::optional<Snapshot>{snapshot(runtime, *tensor)} : std::optional<Snapshot>{};
}
template <class T>
auto snapshot(infinilm::runtime::Runtime &runtime, const std::vector<T> &tensors) {
    using Snapshot = decltype(snapshot(runtime, std::declval<const T &>()));
    std::vector<Snapshot> result;
    result.reserve(tensors.size());
    for (const auto &tensor : tensors) {
        result.push_back(snapshot(runtime, tensor));
    }
    return result;
}

} // namespace detail

template <class OpsKey>
infini::ops::Config implicit_config(infinilm::runtime::Device::Type device_type) {
    if (infini::ops::TuningManager::Instance().IsEnabled()) {
        return infini::ops::Config{};
    }
    return OpsKey::DefaultConfig(device_type);
}

// This boundary owns submission resources only. Callers allocate outputs and
// supply the exact public Ops arguments/configuration; Ops owns computation.
#if defined(INFINILM_V4_FULL_INT8)
template <class OpsKey, bool ShareStreamWorkspace = false, class... Args>
#else
template <class OpsKey, class... Args>
#endif
void submit(infinilm::runtime::Runtime &runtime, RecordingPolicy policy,
            const infini::ops::Config &config,
            const Args &...args) {
    runtime.assertOwnerThread();
    (detail::check_owner(runtime, args), ...);
    infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index(), true};
    const auto views = std::make_tuple(detail::view(args)...);
    if (!runtime.isGraphRecording()) {
        detail::RuntimeWorkspaceHandle handle{runtime};
        std::apply([&](const auto &...values) { OpsKey::Call(handle, config, values...); }, views);
        return;
    }

    auto instance = std::shared_ptr<infini::ops::Operator<OpsKey>>{
        std::apply([&](const auto &...values) { return OpsKey::Make(config, values...); }, views)};
    const auto bytes = instance->workspace_size_in_bytes();
#if defined(INFINILM_V4_FULL_INT8)
    // Prepared CNNL I8Gemm consumes scratch only on the recording stream.
    const auto shared_bytes = ShareStreamWorkspace ? bytes : 0;
    auto workspace = bytes && !shared_bytes ? runtime.allocateMemory(bytes) : std::shared_ptr<infinilm::runtime::Memory>{};
#else
    auto workspace = bytes ? runtime.allocateMemory(bytes) : std::shared_ptr<infinilm::runtime::Memory>{};
#endif
    auto recorded = std::make_tuple(detail::snapshot(runtime, args)...);
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
    const auto submission_stream = runtime.graphSubmissionStream();
    const bool parallel_region = runtime.recordingParallelRegion();
    if (parallel_region && policy == RecordingPolicy::HostOnly) {
        throw std::logic_error("parallel graph branches require capture-safe operators");
    }
#endif
    const bool capture_safe = policy != RecordingPolicy::HostOnly && instance->capture_safe();
    std::function<bool(const infini::ops::HostInputLookup &)> prepare_capture;
    if (!capture_safe && policy != RecordingPolicy::HostOnly) {
        if (auto prepared = std::dynamic_pointer_cast<infini::ops::CapturePreparation>(instance)) {
            prepare_capture = [prepared = std::move(prepared)](const infini::ops::HostInputLookup &host_input) {
                return prepared->PrepareCapture(host_input);
            };
        }
    }
    auto node = std::make_shared<infinilm::execution::graph::RecordedCall>(
        [recorded = std::move(recorded), instance = std::move(instance),
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
         workspace = std::move(workspace), owner = runtime.shared_from_this(), submission_stream](infini::ops::Handle &handle) mutable {
#else
         workspace = std::move(workspace), owner = runtime.shared_from_this()](infini::ops::Handle &handle) mutable {
#endif
            owner->assertOwnerThread();
            infini::rt::DeviceGuard guard{owner->device().type(), owner->device().index(), true};
#if defined(INFINILM_V4_DYNAMIC_OFFSET)
            handle.set_stream(submission_stream);
#else
            handle.set_stream(owner->stream());
#endif
            if (workspace) {
                handle.set_workspace(workspace->data());
                handle.set_workspace_size_in_bytes(workspace->size());
            }
            const auto values = std::apply([](const auto &...args) {
                return std::make_tuple(detail::view(args)...);
            },
                                           recorded);
            std::apply([&](const auto &...args) { (*instance)(handle, args...); }, values);
        },
#if defined(INFINILM_V4_FULL_INT8)
        capture_safe, policy != RecordingPolicy::DeviceOnly, std::move(prepare_capture), shared_bytes);
#elif defined(INFINILM_V4_DYNAMIC_OFFSET)
        capture_safe, !parallel_region && policy != RecordingPolicy::DeviceOnly, std::move(prepare_capture));
#else
        capture_safe, policy != RecordingPolicy::DeviceOnly, std::move(prepare_capture));
#endif
#if defined(INFINI_OPS_BASE_LINEAR_H_) && defined(INFINI_OPS_BASE_ROTARY_EMBEDDING_H_) && defined(INFINI_OPS_BASE_RESHAPE_AND_CACHE_FLASH_H_) && !defined(INFINILM_V4_DYNAMIC_OFFSET)
    if constexpr (std::is_same_v<OpsKey, infini::ops::Linear>
                  || std::is_same_v<OpsKey, infini::ops::RotaryEmbedding>
                  || std::is_same_v<OpsKey, infini::ops::ReshapeAndCacheFlash>) {
        if (capture_safe && runtime.device().type() == infinilm::runtime::Device::Type::kMoore
            && infinilm::moore::fuse_qkv()
            && (!std::is_same_v<OpsKey, infini::ops::Linear> || config.implementation_index() == 3)) {
            node->capture_args = views;
#if defined(INFINI_OPS_PACKED_KV_WRITE)
            if constexpr (std::is_same_v<OpsKey, infini::ops::ReshapeAndCacheFlash>) {
                if (dynamic_cast<const infini::ops::internal::PackedKvWriteConfig *>(&config)) {
                    node->capture_args = std::make_pair(views, true);
                }
            }
#endif
        }
    }
#endif
#if !defined(INFINILM_V4_DYNAMIC_OFFSET)
#if defined(INFINI_OPS_BASE_MUSA_FUSED_ALLREDUCE_RESIDUAL_RMS_NORM_NO_RAW_H_)
    if constexpr (std::is_same_v<OpsKey, infini::ops::MusaFusedAllreduceResidualRmsNormNoRaw>) {
        if (capture_safe && runtime.device().type() == infinilm::runtime::Device::Type::kMoore && infinilm::moore::fuse_gate_input()) {
            node->capture_args = views;
        }
    }
#endif
#if defined(INFINI_OPS_PACKED_GATE_UP)
    if constexpr (std::is_same_v<OpsKey, infini::ops::internal::GateUpSwiglu>) {
        if (capture_safe && config.implementation_index() == 2
            && runtime.device().type() == infinilm::runtime::Device::Type::kMoore && infinilm::moore::fuse_gate_input()) {
            node->capture_args = views;
        }
    }
#endif
#endif
    runtime.addGraphOperator(std::move(node));
}

#if defined(INFINILM_V4_FULL_INT8)
template <class OpsKey, bool ShareStreamWorkspace = false, class... Args>
#else
template <class OpsKey, class... Args>
#endif
void submit(infinilm::runtime::Runtime &runtime, const infini::ops::Config &config,
            const Args &...args) {
#if defined(INFINILM_V4_FULL_INT8)
    submit<OpsKey, ShareStreamWorkspace>(runtime, RecordingPolicy::AllowHostReplay, config, args...);
#else
    submit<OpsKey>(runtime, RecordingPolicy::AllowHostReplay, config, args...);
#endif
}

} // namespace infinilm::execution
