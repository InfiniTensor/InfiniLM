#pragma once
#include "hyper_connections.hpp"
#include <cstdlib>
#include <memory>
#if defined(__linux__) && __has_include(<infini/ops/hygon_mhc.h>)
#include <dlfcn.h>
#include <infini/ops/hygon_mhc.h>
#endif

namespace infinilm::v2::deepseek_v41 {

// Eager only. Like the weights, the packed projection plan belongs to the
// rank and layer, not a batch shape. The intermediate layout is private to
// this pair of calls and never escapes into the persistent decoder state.
class HcuMhc {
    using T = runtime::Tensor;
#if defined(__linux__) && __has_include(<infini/ops/hygon_mhc.h>)
    decltype(&infiniops_hcu_mhc_create) create_;
    decltype(&infiniops_hcu_mhc_destroy) destroy_;
    decltype(&infiniops_hcu_mhc_project) project_;
    decltype(&infiniops_hcu_mhc_boundary) boundary_;
#endif
    explicit HcuMhc(const char *path) {
#if defined(__linux__) && __has_include(<infini/ops/hygon_mhc.h>)
        auto lib = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!lib) {
            throw std::runtime_error(dlerror());
        }
        create_ = reinterpret_cast<decltype(create_)>(dlsym(lib, "infiniops_hcu_mhc_create"));
        destroy_ = reinterpret_cast<decltype(destroy_)>(dlsym(lib, "infiniops_hcu_mhc_destroy"));
        project_ = reinterpret_cast<decltype(project_)>(dlsym(lib, "infiniops_hcu_mhc_project"));
        boundary_ = reinterpret_cast<decltype(boundary_)>(dlsym(lib, "infiniops_hcu_mhc_boundary"));
        if (!create_ || !destroy_ || !project_ || !boundary_) {
            throw std::runtime_error("incompatible HCU mHC provider");
        }
#else
        throw std::runtime_error("HCU mHC provider not built");
#endif
    }

public:
    static const HcuMhc *enabled() {
        auto path = std::getenv("INFINI_HCU_MHC_LIBRARY");
        if (!path || !*path) {
            return nullptr;
        }
        static const HcuMhc instance(path);
        return &instance;
    }

    void project(runtime::Runtime &rt, std::shared_ptr<void> &plan, const HyperConnections &attn,
                 const HyperConnections &ffn, const T &norm, const T &streams, T &intermediate) const {
#if defined(__linux__) && __has_include(<infini/ops/hygon_mhc.h>)
        if (!plan) {
            if (streams->size(1) != 4 || streams->size(2) != 5120) {
                throw std::invalid_argument("HCU mHC requires 4 streams of width 5120");
            }
            using D = runtime::DataType;
            auto check = [](const T &t, const runtime::Shape &shape, D type) {
                if (!t || t->shape() != shape || t->dtype() != type || !t->is_contiguous()) {
                    throw std::invalid_argument("invalid HCU mHC weight shape, type or strides");
                }
            };
            for (auto hc : {&attn, &ffn}) {
                check(hc->weight, {24, 20480}, D::kFloat32);
                check(hc->scale, {3}, D::kFloat32);
                check(hc->bias, {24}, D::kFloat32);
            }
            check(norm, {5120}, D::kBFloat16);
            void *raw = nullptr;
            if (auto error = create_(&raw, rt.device().index(), rt.stream(), attn.weight->data(), ffn.weight->data())) {
                throw std::runtime_error(error);
            }
            plan.reset(raw, destroy_);
        }
        if (auto error = project_(plan.get(), streams->size(0), streams->data(), attn.scale->data(),
                                  attn.bias->data(), attn.rms_eps, attn.eps, attn.iterations, intermediate->data())) {
            throw std::runtime_error(error);
        }
#endif
    }

    void boundary(const std::shared_ptr<void> &plan, const HyperConnections &ffn, const T &streams,
                  const T &branch, const T &intermediate, const T &norm, T &updated, T &next, T &normalized) const {
#if defined(__linux__) && __has_include(<infini/ops/hygon_mhc.h>)
        if (auto error = boundary_(plan.get(), streams->size(0), streams->data(), branch->data(), intermediate->data(),
                                   ffn.scale->data(), ffn.bias->data(), norm->data(), ffn.rms_eps, ffn.eps,
                                   ffn.iterations, updated->data(), next->data(), normalized->data())) {
            throw std::runtime_error(error);
        }
#endif
    }
};
} // namespace infinilm::v2::deepseek_v41
