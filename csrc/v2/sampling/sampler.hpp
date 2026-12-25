#pragma once
#include "execution/submit.hpp"
#include "types.hpp"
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
inline auto provider() {
    static auto fn = []() -> decltype(&infiniops_hcu_sample_v1) {
        const char *path = std::getenv("INFINI_HCU_SAMPLING_LIBRARY");
        auto handle = dlopen(path ? path : "libinfiniops_hcu_sampling.so", RTLD_NOW | RTLD_LOCAL);
        if (!handle && path) {
            throw std::runtime_error(dlerror());
        }
        return handle ? reinterpret_cast<decltype(&infiniops_hcu_sample_v1)>(dlsym(handle, "infiniops_hcu_sample_v1")) : nullptr;
    }();
    return fn;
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
                                      runtime::Tensor ids, const std::vector<SamplingRow> &rows, const int32_t *offsets = nullptr) {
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
    std::vector<int32_t> top(rows.size() * width);
    std::vector<float> report(candidates < 0 ? 0 : rows.size() * (3 + width));
    if (auto err = provider()(rt.device().index(), rt.stream(), dtype, logits->data(), logits->numel() / vocab,
                              vocab, rows.size(), params.data(), reinterpret_cast<int64_t *>(ids->data()), width,
                              report.empty() ? nullptr : report.data(), top.data())) {
        throw std::runtime_error(err);
    }
    if (report.empty()) {
        return {};
    }
    std::vector<TokenScore> scores(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        if (rows[i].top_logprobs < 0) {
            continue;
        }
        auto p = report.begin() + i * (width + 3);
        auto &s = scores[i];
        s.logprob = p[0];
        s.sampling_logprob = p[1];
        s.support = rows[i].sampling_mask ? int(p[2]) : 0;
        int n = std::max(s.support, rows[i].top_logprobs);
        if (n > width) {
            throw std::runtime_error("invalid sampling support size");
        }
        auto start = top.begin() + i * width;
        s.ids.assign(start, start + n);
        s.logprobs.assign(p + 3, p + 3 + n);
    }
    return scores;
#else
    throw std::runtime_error("no V2 sampling provider for this build");
#endif
}
} // namespace infinilm::v2::sampling
#ifdef INFINILM_V2_HCU_SAMPLER
#undef INFINILM_V2_HCU_SAMPLER
#endif
