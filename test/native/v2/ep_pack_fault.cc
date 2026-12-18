// Test-only provider proxy: make one source fail before the first peer exchange.
#include "v2/engine/sparse/provider.hpp"
#include <atomic>
#include <cstdlib>
#include <dlfcn.h>

using namespace infinilm::v2;
namespace {
const SparseProvider *real;
int fail_once(SparseLayout l, const void *x, const int *ids, const float *w, const int *counts, int *slots, void *out, void *stream) {
    static std::atomic<bool> injected{false};
    if (!injected.exchange(true)) {
        return -1;
    }
    return real->pack(l, x, ids, w, counts, slots, out, stream);
}
} // namespace
extern "C" const SparseProvider *infinilm_sparse_v1() {
    const char *path = std::getenv("V2_TEST_REAL_PROVIDER");
    if (!path) {
        return nullptr;
    }
    auto handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!handle) {
        return nullptr;
    }
    auto init = reinterpret_cast<const SparseProvider *(*)()>(dlsym(handle, "infinilm_sparse_v1"));
    if (!init || !(real = init())) {
        return nullptr;
    }
    static SparseProvider proxy = *real;
    proxy.pack = fail_once;
    return &proxy;
}
