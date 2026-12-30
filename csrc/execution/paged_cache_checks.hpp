#pragma once

#include "submit.hpp"

namespace infinilm::execution::paged_cache_checks {

// Logical [2, pages, tokens, heads, dim], physically contiguous by head
// inside each page. Validate all strides before backing up graph write views.
inline bool mars_head_major(const infinilm::runtime::Tensor &cache) {
    if (!cache || cache->device().type() != infinilm::runtime::Device::Type::kMars
        || cache->dtype() != infinilm::runtime::DataType::kBFloat16
        || cache->ndim() != 5 || cache->size(0) != 2 || cache->size(1) == 0
        || cache->size(2) != 256 || cache->size(3) == 0 || cache->size(4) != 128) {
        return false;
    }
    const auto &strides = cache->strides();
    const auto page = cache->size(3) * 256 * 128;
    return strides[4] == 1 && strides[3] == 256 * 128 && strides[2] == 128
        && strides[1] == static_cast<int64_t>(page)
        && strides[0] == static_cast<int64_t>(cache->size(1) * page);
}

// LM owns association and empty-request policy. Empty never selects a provider.
inline std::optional<infini::ops::Config> validate(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &kc,
    const infinilm::runtime::Tensor &vc, const infinilm::runtime::Tensor &k,
    const infinilm::runtime::Tensor &v, const infinilm::runtime::Tensor &slots) {
    runtime.assertOwnerThread();
    for (const auto &tensor : {kc, vc, k, v, slots}) {
        detail::check_owner(runtime, tensor);
    }
    if (!slots->size(0)) {
        return std::nullopt;
    }
    return infini::ops::ReshapeAndCacheFlash::DefaultConfig(runtime.device().type());
}

} // namespace infinilm::execution::paged_cache_checks
