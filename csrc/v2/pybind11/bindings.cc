#include "scheduler_engine.hpp"

PYBIND11_MODULE(_native_v2, module) {
    // Shared Tensor, Device and cache configuration types are registered once.
    pybind11::module_::import("_infinilm");
    infinilm::v2::bind_native_serving_engine(module);
    infinilm::v2::bind_deepseek_serving_engine(module);
}
