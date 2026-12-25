#pragma once
#include "execution/submit.hpp"
#include "score_buffer.hpp"
#include <algorithm>
#include <stdexcept>
#if defined(__linux__) && __has_include(<infini/ops/hygon_sampling.h>)
#include <cstdlib>
#include <dlfcn.h>
#include <infini/ops/hygon_sampling.h>
#define INFINILM_V2_HCU_SAMPLER
#endif

namespace infinilm::v2::sampling {

#ifdef INFINILM_V2_HCU_SAMPLER
inline auto provider(bool async = false) {
    static auto handle = []() {
        const char *path = std::getenv("INFINI_HCU_SAMPLING_LIBRARY");
        auto handle = dlopen(path ? path : "libinfiniops_hcu_sampling.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle && path) {
            throw std::runtime_error(dlerror());
        }
        return handle;
    }();
    using Fn = decltype(&infiniops_hcu_sample_v1);
    static auto sync_fn = handle ? reinterpret_cast<Fn>(dlsym(handle, "infiniops_hcu_sample_v1")) : nullptr;
    static auto async_fn = handle ? reinterpret_cast<Fn>(dlsym(handle, "infiniops_hcu_sample_async_v1")) : nullptr;
    return async ? async_fn : sync_fn;
}
#endif

inline bool available(runtime::Device::Type device) {
#ifdef INFINILM_V2_HCU_SAMPLER
    return device == runtime::Device::Type::kHygon && provider();
#else
    (void)device;
    return false;
#endif
}

inline bool required(const std::vector<SamplingRow> &rows) {
    return std::any_of(rows.begin(), rows.end(), [](const SamplingRow &r) { return !r.greedy() || r.top_logprobs >= 0; });
}

// Executes outside the forward graph, on the executor's own stream. Offsets
// select packed prefill tails when the model hasn't applied the gather itself.
inline std::vector<TokenScore> sample(runtime::Runtime &rt, const runtime::Tensor &logits,
                                      runtime::Tensor ids, const std::vector<SamplingRow> &rows, const int32_t *offsets = nullptr, ScoreBuffer *pending = nullptr) {
#ifdef INFINILM_V2_HCU_SAMPLER
    if (!available(rt.device().type()) || !logits->is_contiguous() || rows.empty() || ids->numel() != rows.size() || ids->dtype() != runtime::DataType::kInt64 || !ids->is_contiguous()) {
        throw std::invalid_argument("invalid V2 sampling device or tensors");
    }
    HcuLogitsType dtype;
    switch (logits->dtype()) {
    case runtime::DataType::kFloat32:
        dtype = HcuLogitsType::F32;
        break;
    case runtime::DataType::kFloat16:
        dtype = HcuLogitsType::F16;
        break;
    case runtime::DataType::kBFloat16:
        dtype = HcuLogitsType::BF16;
        break;
    default:
        throw std::invalid_argument("invalid sampling dtype");
    }
    int vocab = logits->shape().back();
    int candidates = -1;
    std::vector<HcuSampleRow> params;
    for (auto &r : rows) {
        int64_t index = offsets ? offsets[params.size() + 1] - 1 : int64_t(params.size());
        params.push_back({index, r.temperature, r.top_p, r.top_k, r.uniform});
        candidates = std::max(candidates, r.top_logprobs);
        if (r.sampling_mask) {
            candidates = std::max(candidates, r.greedy() ? 1 : r.top_k);
        }
    }
    if (candidates > vocab) {
        throw std::invalid_argument("candidate count exceeds vocabulary");
    }
    int width = std::max(0, candidates);
    ScoreBuffer local;
    const bool deferred = pending && candidates >= 0 && provider(true);
    auto &buffer = deferred ? *pending : local;
    if (candidates >= 0) {
        buffer.prepare(rt, rows, width);
    }
    if (auto err = provider(deferred)(rt.device().index(), rt.stream(), dtype, logits->data(), logits->numel() / vocab,
                                      vocab, rows.size(), params.data(), reinterpret_cast<int64_t *>(ids->data()), width,
                                      candidates < 0 ? nullptr : buffer.values(), width ? buffer.ids() : nullptr)) {
        throw std::runtime_error(err);
    }
    std::vector<TokenScore> scores;
    local.collect(scores);
    return scores;
#else
    throw std::runtime_error("no V2 sampling provider for this build");
#endif
}
} // namespace infinilm::v2::sampling
#ifdef INFINILM_V2_HCU_SAMPLER
#undef INFINILM_V2_HCU_SAMPLER
#endif
