#pragma once

#include "../../../weights/weights.hpp"
#include <stdexcept>

namespace infinilm::layers::moe {

// The loader exposes [expert, output, input] views over contiguous K x N
// matrices. Restore the native ND view without copying unless the caller
// explicitly requested packed weights during model finalization.
inline void prepare_i8_experts(runtime::Runtime &runtime, weights::Weight &bank, bool pre_transpose) {
    auto nd = bank->permute({0, 2, 1});
    if (!pre_transpose) {
        bank.tensor() = nd;
        return;
    }
    const auto experts = nd->size(0);
    const auto k = nd->size(1);
    const auto n = nd->size(2);
    if (k % 16 || n % 32) {
        throw std::invalid_argument("Packed INT8 experts require 16 x 32 tile alignment");
    }
    // Reuse the bank's storage. At most one expert needs scratch space.
    for (size_t i = 0; i < experts; ++i) {
        auto matrix = nd->narrow({{0, i, 1}});
        auto nz = matrix->view({k / 16, 16, n / 32, 32})
                      ->permute({2, 0, 1, 3})
                      ->contiguous(runtime);
        matrix->view({k * n})->copy_from(runtime, nz->view({k * n}));
        runtime.syncStream();
    }
    bank.tensor() = nd->view({experts, n / 32, k / 16, 16, 32});
}

} // namespace infinilm::layers::moe
