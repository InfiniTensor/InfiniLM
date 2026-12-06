#pragma once

#include "../../layers/linear/linear.hpp"
#include "runtime/runtime.hpp"

namespace infinilm::models::gemma4_unified {

inline std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> make_gemma4_linear(
    infinilm::runtime::Runtime &runtime, size_t in_features, size_t out_features,
    bool bias, infinilm::runtime::DataType dtype) {
    // InfiniOps registers cuBLAS at index 0 for NVIDIA GEMM. Pin its
    // accumulation policy for Gemma 4 instead of using the provider default.
    constexpr size_t cublas_implementation = 0;
    std::optional<size_t> implementation;
    if (runtime.device().type() == infinilm::runtime::Device::Type::kNvidia) {
        implementation = cublas_implementation;
    }
    return std::make_shared<infinilm::layers::linear::ReplicatedLinear>(
        runtime, in_features, out_features,
        std::make_shared<infinilm::quantization::NoneQuantization>(
            nullptr, std::nullopt, implementation),
        bias, dtype);
}

} // namespace infinilm::models::gemma4_unified
