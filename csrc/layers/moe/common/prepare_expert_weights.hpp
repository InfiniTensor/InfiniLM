#pragma once

#include "../../../execution/submit.hpp"
#include "../../../weights/weights.hpp"
#include <infini/ops.h>

namespace infinilm::layers::moe {

#if defined(INFINI_OPS_API_TRANS_MATMUL_WEIGHT_NZ)
inline void pack_expert_bank(runtime::Runtime &runtime, weights::Weight &bank, const std::vector<size_t> &shape) {
    using Packer = infini::ops::TransMatmulWeightNz;
    const auto device = runtime.device().type();
    auto nd = bank.tensor();
    // Keep checkpoint aliases valid and bound scratch space to one bank.
    auto packed = runtime::Tensor::empty(runtime, shape, nd->dtype());
    try {
        execution::submit<Packer>(runtime, execution::RecordingPolicy::HostOnly,
                                  Packer::DefaultConfig(device), nd, packed);
        auto storage = nd->view(shape);
        storage->copy_from(runtime, packed);
        runtime.syncStream();
        bank.tensor() = storage;
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}
#endif

inline void prepare_bf16_experts(runtime::Runtime &runtime, weights::Weight &bank, bool pre_transpose) {
#if defined(INFINI_OPS_API_TRANS_MATMUL_WEIGHT_NZ) && defined(INFINI_OPS_API_NPU_GROUPED_MATMUL)
    if (!pre_transpose || bank->dtype() != runtime::DataType::kBFloat16 ||
        bank->ndim() != 3 || !bank->is_contiguous()) {
        return;
    }
    const auto device = runtime.device().type();
    const auto shape = infini::ops::PackedBf16ExpertShape(device, bank->size(0), bank->size(1), bank->size(2));
    if (!shape.empty() && !infini::ops::TransMatmulWeightNz::active_implementation_indices(device).empty() &&
        !infini::ops::NpuGroupedMatmul::active_implementation_indices(device).empty()) {
        pack_expert_bank(runtime, bank, shape);
    }
#endif
}

// Restore the loader's contiguous [expert, K, N] view. Packing is optional
// and requires a storage contract shared by the packer and the consumer.
inline void prepare_i8_experts(runtime::Runtime &runtime, weights::Weight &bank, bool pre_transpose) {
    auto nd = bank->permute({0, 2, 1});
    bank.tensor() = nd;
#if defined(INFINI_OPS_API_TRANS_MATMUL_WEIGHT_NZ) && defined(INFINI_OPS_API_MOE_GROUPED_MATMUL)
    if (!pre_transpose) {
        return;
    }
    using Packer = infini::ops::TransMatmulWeightNz;
    const auto device = runtime.device().type();
    const auto shape = infini::ops::PackedInt8ExpertShape(device, nd->size(0), nd->size(1), nd->size(2));
    if (shape.empty() || Packer::active_implementation_indices(device).empty() ||
        infini::ops::MoeGroupedMatmul::active_implementation_indices(device).empty()) {
        return;
    }
    pack_expert_bank(runtime, bank, shape);
#endif
}

} // namespace infinilm::layers::moe
