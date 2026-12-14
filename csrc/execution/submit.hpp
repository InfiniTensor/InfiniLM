#pragma once

#include "execution/graph/graph.hpp"
#include "runtime/runtime.hpp"
#include <infini/ops.h>
#include <infini/rt/device_guard.h>
#include <tuning.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <unistd.h>
#include <utility>
#include <vector>

namespace infinilm::execution {

enum class RecordingPolicy { AllowHostReplay,
                             DeviceOnly,
                             HostOnly };

namespace detail {

// CPU-side submission profiler behind INFINILM_PROFILE_SUBMIT. Per-thread and
// per-operator-type so TP ranks can be compared; idle cost is one cached branch.
struct SubmitProfile {
    static constexpr int kMaxEntries = 128;
    struct Entry {
        std::string_view name{};
        unsigned long long calls = 0;
        double ms = 0.0;
    };
    struct Totals {
        unsigned long long calls = 0;
        double guard_ms = 0.0;
        double views_ms = 0.0;
        double call_ms = 0.0;
    };
    static bool enabled() {
        static const bool value = std::getenv("INFINILM_PROFILE_SUBMIT") != nullptr;
        return value;
    }
    static Entry *entries() {
        static thread_local Entry storage[kMaxEntries]{};
        return storage;
    }
    static int &count() {
        static thread_local int value = 0;
        return value;
    }
    static Totals &totals() {
        static thread_local Totals value;
        return value;
    }
    static int slot(std::string_view name) {
        int &n = count();
        if (n < kMaxEntries) {
            entries()[n].name = name;
            return n++;
        }
        return kMaxEntries - 1;
    }
    static double ms_since(const std::chrono::steady_clock::time_point &t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    static void record(int index, double call_ms, double guard_ms, double views_ms) {
        Totals &t = totals();
        Entry &e = entries()[index];
        ++e.calls;
        e.ms += call_ms;
        ++t.calls;
        t.call_ms += call_ms;
        t.guard_ms += guard_ms;
        t.views_ms += views_ms;
        if (t.calls % 40000 == 0) {
            dump();
        }
    }
    static void dump() {
        Totals &t = totals();
        Entry *e = entries();
        const int n = std::min(count(), kMaxEntries);
        std::fprintf(stderr, "[SubmitProfile thread=%ld] calls=%llu guard=%.1fms views=%.1fms call=%.1fms (%.2f us/call)\n",
                     static_cast<long>(gettid()), t.calls, t.guard_ms, t.views_ms, t.call_ms,
                     t.calls ? (t.guard_ms + t.views_ms + t.call_ms) * 1000.0 / t.calls : 0.0);
        std::vector<int> order(n);
        for (int i = 0; i < n; ++i) {
            order[i] = i;
        }
        std::sort(order.begin(), order.end(), [e](int a, int b) { return e[a].ms > e[b].ms; });
        for (int i = 0; i < std::min(n, 24); ++i) {
            const Entry &x = e[order[i]];
            std::fprintf(stderr, "[SubmitProfile]   %-34.*s calls=%-7llu total=%8.1fms avg=%6.2fus\n",
                         static_cast<int>(x.name.size()), x.name.data(), x.calls, x.ms,
                         x.calls ? x.ms * 1000.0 / x.calls : 0.0);
        }
    }
};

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
template <class OpsKey, class... Args>
void submit(infinilm::runtime::Runtime &runtime, RecordingPolicy policy,
            const infini::ops::Config &config,
            const Args &...args) {
    const bool profile = detail::SubmitProfile::enabled();
    const auto t_start = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    runtime.assertOwnerThread();
    (detail::check_owner(runtime, args), ...);
    infini::rt::DeviceGuard guard{runtime.device().type(), runtime.device().index(), true};
    const auto t_guard = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto views = std::make_tuple(detail::view(args)...);
    const auto t_views = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!runtime.isGraphRecording()) {
        detail::RuntimeWorkspaceHandle handle{runtime};
        std::apply([&](const auto &...values) { OpsKey::Call(handle, config, values...); }, views);
        if (profile) {
            thread_local const int index = detail::SubmitProfile::slot(infini::ops::detail::OperatorName<OpsKey>());
            detail::SubmitProfile::record(index, detail::SubmitProfile::ms_since(t_views),
                                          detail::SubmitProfile::ms_since(t_start),
                                          detail::SubmitProfile::ms_since(t_guard));
        }
        return;
    }

    auto instance = std::shared_ptr<infini::ops::Operator<OpsKey>>{
        std::apply([&](const auto &...values) { return OpsKey::Make(config, values...); }, views)};
    const auto bytes = instance->workspace_size_in_bytes();
    auto workspace = bytes ? runtime.allocateMemory(bytes) : std::shared_ptr<infinilm::runtime::Memory>{};
    auto recorded = std::make_tuple(detail::snapshot(runtime, args)...);
    const bool capture_safe = policy != RecordingPolicy::HostOnly && instance->capture_safe();
    std::function<bool(const infini::ops::HostInputLookup &)> prepare_capture;
    if (!capture_safe && policy != RecordingPolicy::HostOnly) {
        if (auto prepared = std::dynamic_pointer_cast<infini::ops::CapturePreparation>(instance)) {
            prepare_capture = [prepared = std::move(prepared)](const infini::ops::HostInputLookup &host_input) {
                return prepared->PrepareCapture(host_input);
            };
        }
    }
    runtime.addGraphOperator(std::make_shared<infinilm::execution::graph::RecordedCall>(
        [recorded = std::move(recorded), instance = std::move(instance),
         workspace = std::move(workspace), owner = runtime.shared_from_this()](infini::ops::Handle &handle) mutable {
            owner->assertOwnerThread();
            infini::rt::DeviceGuard guard{owner->device().type(), owner->device().index(), true};
            handle.set_stream(owner->stream());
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
        capture_safe, policy != RecordingPolicy::DeviceOnly, std::move(prepare_capture)));
}

template <class OpsKey, class... Args>
void submit(infinilm::runtime::Runtime &runtime, const infini::ops::Config &config,
            const Args &...args) {
    submit<OpsKey>(runtime, RecordingPolicy::AllowHostReplay, config, args...);
}

} // namespace infinilm::execution
