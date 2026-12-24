#pragma once
#include "execution/submit.hpp"
#if defined(__linux__) && __has_include(<infini/ops/hygon_quant.h>)
#include <cstdlib>
#include <dlfcn.h>
#include <infini/ops/hygon_quant.h>
#endif

namespace infinilm::v2::deepseek_v41 {

// Optional HCU wheel dependency. Resolve once when binding CT weights, not
// at startup of unrelated models or the original MXFP4 path.
class ChannelQuant {
    using T = runtime::Tensor;
    using D = runtime::DataType;
#if defined(__linux__) && __has_include(<infini/ops/hygon_quant.h>)
    struct Provider {
        decltype(&infiniops_hcu_w8a8) linear;
        decltype(&infiniops_hcu_w4a8_moe) moe;
        Provider() {
            const char *path = std::getenv("INFINI_HCU_QUANT_LIBRARY");
            auto handle = dlopen(path ? path : "libinfiniops_hcu_quant.so", RTLD_NOW | RTLD_LOCAL);
            if (!handle) {
                throw std::runtime_error(dlerror());
            }
            linear = reinterpret_cast<decltype(linear)>(dlsym(handle, "infiniops_hcu_w8a8"));
            moe = reinterpret_cast<decltype(moe)>(dlsym(handle, "infiniops_hcu_w4a8_moe"));
            if (!linear || !moe) {
                throw std::runtime_error("Missing HCU channel quantization symbols");
            }
        }
    };
    static Provider &provider() {
        static Provider p;
        return p;
    }
    static void check_error(const char *error) {
        if (error) {
            throw std::runtime_error(error);
        }
    }
#endif
    static void require(const T &t, D type, runtime::Shape shape) {
        if (!t || t->dtype() != type || t->shape() != shape || !t->is_contiguous()) {
            throw std::invalid_argument("Unexpected channel quantization tensor layout");
        }
    }

public:
    static void initialize() {
#if defined(__linux__) && __has_include(<infini/ops/hygon_quant.h>)
        (void)provider();
#else
        throw std::runtime_error("Rebuild with the InfiniOps HCU quantization provider header");
#endif
    }

    static void linear(runtime::Runtime &rt, const T &x, const T &w, const T &scale, T &y) {
#if defined(__linux__) && __has_include(<infini/ops/hygon_quant.h>)
        const auto m = x->size(0), k = x->size(1), n = y->size(1);
        require(x, D::kBFloat16, {m, k});
        require(w, D::kInt8, {n, k});
        require(scale, D::kFloat32, {n});
        require(y, D::kBFloat16, {m, n});
        check_error(provider().linear(rt.device().index(), rt.stream(), m, k, n, x->data(), w->data(), scale->data(), y->data()));
#else
        initialize();
#endif
    }
    struct Experts {
        T down, scale, shared_scale;
    };
    static void experts(runtime::Runtime &rt, const T &x, const T &ids, const T &weights,
                        const T &packed, const T &scales, const Experts &ct, const std::optional<T> &shared,
                        int first, int world, float limit, size_t width, T &out) {
#if defined(__linux__) && __has_include(<infini/ops/hygon_quant.h>)
        const size_t m = x->size(0), h = x->size(1), k = ids->size(1), e = packed->size(0);
        require(packed, D::kInt8, {e, 2 * width, h / 2});
        require(scales, D::kFloat32, {e, 2 * width, 1});
        require(ct.down, D::kInt8, {e, h, width / 2});
        require(ct.scale, D::kFloat32, {e, h, 1});
        if (shared) {
            require(*shared, D::kInt8, {3, width * h});
            require(ct.shared_scale, D::kFloat32, {2 * width + h});
        }
        int expected = (m * k + e * world - 1) / (e * world);
        check_error(provider().moe(rt.device().index(), rt.stream(), m, h, width, k, e, first, expected, limit,
                                   x->data(), ids->data(), weights->data(), packed->data(), scales->data(), ct.down->data(), ct.scale->data(),
                                   shared ? (*shared)->data() : nullptr, shared ? ct.shared_scale->data() : nullptr, out->data()));
#else
        initialize();
#endif
    }
};
} // namespace infinilm::v2::deepseek_v41
