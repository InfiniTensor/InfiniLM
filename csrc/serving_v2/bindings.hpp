#pragma once

#include <pybind11/pybind11.h>

namespace infinilm::serving_v2 {

void bind_native_serving_engine(pybind11::module_ &module);

} // namespace infinilm::serving_v2
