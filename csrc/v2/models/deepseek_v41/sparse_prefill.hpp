#pragma once
#include "execution/submit.hpp"
#include <cstdlib>
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
#include <dlfcn.h>
#include <infini/ops/hygon_sparse.h>
#endif

namespace infinilm::v2::deepseek_v41 {

// Eager-only provider. Graph buckets never bind it: the vendor wheel
// allocates scratch and dispatches FlashMLA through its Python binding.
class SparsePrefill {
    using T = runtime::Tensor;
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
    decltype(&infiniops_hcu_index_logits) score_;
#if defined(INFINIOPS_HCU_CANDIDATE_LOGITS)
    decltype(&infiniops_hcu_candidate_logits) candidate_score_;
#endif
    decltype(&infiniops_hcu_sparse_prefill) attend_;
#endif
    explicit SparsePrefill(const char *path) {
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
        auto handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            throw std::runtime_error(dlerror());
        }
        score_ = reinterpret_cast<decltype(score_)>(dlsym(handle, "infiniops_hcu_index_logits"));
#if defined(INFINIOPS_HCU_CANDIDATE_LOGITS)
        candidate_score_ = reinterpret_cast<decltype(candidate_score_)>(dlsym(handle, "infiniops_hcu_candidate_logits"));
#endif
        attend_ = reinterpret_cast<decltype(attend_)>(dlsym(handle, "infiniops_hcu_sparse_prefill"));
        if (!score_ || !attend_) {
            throw std::runtime_error("incompatible HCU sparse provider");
        }
#else
        throw std::runtime_error("HCU sparse provider not built");
#endif
    }

public:
    static const SparsePrefill *enabled() {
        auto path = std::getenv("INFINI_HCU_SPARSE_LIBRARY");
        if (!path || !*path) {
            return nullptr;
        }
        static const SparsePrefill provider(path);
        return &provider;
    }

    bool supports_candidates() const {
#if defined(INFINIOPS_HCU_CANDIDATE_LOGITS)
        return candidate_score_ != nullptr;
#else
        return false;
#endif
    }

    void score(runtime::Runtime &rt, const T &q, const T &weights, const T &keys, const T &pages,
               const T &requests, const T &lengths, int page, T &out, size_t width, const T &blocks) const {
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
        if (q->size(2) != 128 || keys->size(1) != 68) {
            throw std::invalid_argument("LightOp FP4 index requires 128-channel keys");
        }
        auto invoke = [&](auto fn, auto... extra) {
            if (auto error = fn(rt.device().index(), rt.stream(), q->size(0), q->size(1), width,
                                pages->size(0), pages->size(1), page, keys->size(0), q->data(), weights->data(),
                                reinterpret_cast<const uint8_t *>(keys->data()), reinterpret_cast<const int *>(pages->data()),
                                reinterpret_cast<const int *>(requests->data()), reinterpret_cast<const int *>(lengths->data()),
                                extra..., reinterpret_cast<float *>(out->data()))) {
                throw std::runtime_error(error);
            }
        };
#if defined(INFINIOPS_HCU_CANDIDATE_LOGITS)
        if (blocks && candidate_score_) {
            return invoke(candidate_score_, reinterpret_cast<const int *>(blocks->data()), blocks->size(1), out->size(1) / blocks->size(1));
        }
#endif
        if (blocks || width != out->size(1)) {
            throw std::invalid_argument("invalid dense LightOp output");
        }
        invoke(score_);
#endif
    }

    void attend(runtime::Runtime &rt, const T &q, T bank, T joint, const T &sink, T &out,
                size_t local, const T &ids = {}, const T &kv = {}) const {
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
        auto rows = q->size(0);
        if (q->size(2) != 512 || joint->size(0) != rows || bank->size(0) < local + (ids ? ids->numel() : 0) || (ids && (!kv || kv->size(1) != 288 || ids->numel() % rows))) {
            throw std::invalid_argument("invalid HCU sparse prefill workspace");
        }
        if (auto error = attend_(rt.device().index(), rt.stream(), rows, q->size(1), joint->size(2), local,
                                 ids ? ids->numel() / rows : 0, kv ? kv->size(0) : 0, q->data(), bank->data(),
                                 reinterpret_cast<int *>(joint->data()), ids ? reinterpret_cast<const int *>(ids->data()) : nullptr,
                                 kv ? reinterpret_cast<const uint8_t *>(kv->data()) : nullptr,
                                 reinterpret_cast<const float *>(sink->data()), out->data())) {
            throw std::runtime_error(error);
        }
#endif
    }
};
} // namespace infinilm::v2::deepseek_v41
