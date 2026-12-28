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
    decltype(&infiniops_hcu_sparse_prefill) attend_;
#endif
    explicit SparsePrefill(const char *path) {
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
        auto handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!handle) {
            throw std::runtime_error(dlerror());
        }
        score_ = reinterpret_cast<decltype(score_)>(dlsym(handle, "infiniops_hcu_index_logits"));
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

    void score(runtime::Runtime &rt, const T &q, const T &weights, const T &keys, const T &pages,
               const T &requests, const T &lengths, int page, T &out) const {
#if defined(__linux__) && __has_include(<infini/ops/hygon_sparse.h>)
        if (q->size(2) != 128 || keys->size(1) != 68) {
            throw std::invalid_argument("LightOp FP4 index requires 128-channel keys");
        }
        if (auto error = score_(rt.device().index(), rt.stream(), q->size(0), q->size(1), out->size(1),
                                pages->size(0), pages->size(1), page, keys->size(0), q->data(), weights->data(),
                                reinterpret_cast<const uint8_t *>(keys->data()), reinterpret_cast<const int *>(pages->data()),
                                reinterpret_cast<const int *>(requests->data()), reinterpret_cast<const int *>(lengths->data()),
                                reinterpret_cast<float *>(out->data()))) {
            throw std::runtime_error(error);
        }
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
