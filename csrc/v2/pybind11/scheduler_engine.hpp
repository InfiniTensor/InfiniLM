#pragma once

#include <pybind11/pybind11.h>

namespace infinilm::v2 {

void bind_native_serving_engine(pybind11::module_ &module);
void bind_deepseek_serving_engine(pybind11::module_ &module);

} // namespace infinilm::v2
