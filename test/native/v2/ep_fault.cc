// LD_PRELOAD only in a disposable test process. Report a failure to one
// participant *after* enqueue so the underlying RCCL group can drain.
#include <atomic>
#include <cstdio>
#include <dlfcn.h>
#include <infiniccl/infiniccl.h>

extern "C" infinicclResult_t infinicclAllGather(const void *src, void *dst, size_t count,
                                                infinicclDataType_t type, infinicclComm_t comm, void *stream) {
    static const auto real = reinterpret_cast<decltype(&infinicclAllGather)>(
        dlsym(dlopen("libinfiniccl.so", RTLD_NOW | RTLD_NOLOAD), "infinicclAllGather"));
    static std::atomic<bool> injected{false};
    if (!real) {
        return infinicclInternalError;
    }
    auto result = real(src, dst, count, type, comm, stream);
    if (result == infinicclSuccess && type == infinicclInt32 && count == 17 && !injected.exchange(true)) {
        std::fprintf(stderr, "V2_TEST_INJECTED: sparse count exchange\n");
        return infinicclRemoteError;
    }
    return result;
}
