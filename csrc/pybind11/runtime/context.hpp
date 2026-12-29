#pragma once

#include <pybind11/pybind11.h>

#include <cstdint>
#include <stdexcept>
#include <string>

#include "runtime/context.hpp"
#include "runtime/runtime.hpp"
#include <infiniccl/infiniccl.h>

namespace py = pybind11;

namespace infinilm::runtime::context {

inline void bind(py::module &m) {
    // Device management
    m.def("get_device", &getDevice, "Get the current active device");
    m.def("get_device_count", &getDeviceCount,
          "Get the number of available devices of a specific type",
          py::arg("device_type"));
    m.def("set_device", &setDevice,
          "Set the current active device",
          py::arg("device"));

    // Stream and handle management
    m.def(
        "get_stream", []() { return reinterpret_cast<std::uintptr_t>(currentRuntime()->stream()); },
        "Get the current stream as an integer handle");

    // Synchronization
    m.def(
        "sync_stream", []() { currentRuntime()->syncStream(); }, "Synchronize the current stream");
    m.def(
        "sync_device", []() { currentRuntime()->syncDevice(); }, "Synchronize the current device");

    // CCL capability: whether the backend requires every rank to see all
    // peer devices for p2p (no per-rank visible-device isolation). Constant
    // per build; queryable before any communicator exists.
    m.def(
        "ccl_requires_full_peer_device_visibility",
        []() {
            int requires_full_visibility = 0;
            const auto status = infinicclRequiresFullPeerDeviceVisibility(&requires_full_visibility);
            if (status != infinicclSuccess) {
                throw std::runtime_error(
                    "infinicclRequiresFullPeerDeviceVisibility failed with status " + std::to_string(static_cast<int>(status)));
            }
            return requires_full_visibility != 0;
        },
        "Whether the CCL backend requires full peer-device visibility for p2p");
}

} // namespace infinilm::runtime::context
