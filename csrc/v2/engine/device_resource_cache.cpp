#include "device_resource_cache.hpp"
#include "execution/graph/graph.hpp"
#include <cstdlib>
#include <stdexcept>
#if defined(__linux__) && __has_include(<flashinfer_decode_api.h>)
#define INFINILM_HAS_FI_DECODE 1
#include <climits>
#include <dlfcn.h>
#include <flashinfer_decode_api.h>
#include <map>
#include <spdlog/spdlog.h>
#include <vector>
#endif
namespace infinilm::v2 {
namespace {
thread_local DeviceResourceCache *owner = nullptr;
}
struct DeviceResourceCache::Impl {
#ifdef INFINILM_HAS_FI_DECODE
    struct Module {
        void *lib{}, *handle{};
        const FiDecodeApi *api{};
        ~Module() {
            if (handle) {
                api->close(handle);
            }
            if (lib) {
                dlclose(lib);
            }
        }
    };
    struct Slot {
        std::shared_ptr<Module> module;
        void *handle{};
        int heads{}, kvheads{};
        ~Slot() {
            if (handle) {
                module->api->destroy(handle);
            }
        }
    };
    std::shared_ptr<Module> module;
    std::map<std::tuple<int, int, int, bool>, std::shared_ptr<Slot>> slots;
    std::shared_ptr<Slot> active;
    std::vector<int32_t> offsets, ids, last;
    size_t prepares = 0, launches = 0;
    int rows{}, page{}, width{};
    bool fixed{};
    static void check(const char *err) {
        if (err) {
            throw std::runtime_error(err);
        }
    }
    void prepare() {
        check(module->api->prepare(active->handle, offsets.data(), ids.data(), last.data(), fixed));
        ++prepares;
    }
#endif
    const char *artifact = std::getenv("INFINILM_V2_FLASHINFER_MODULE");
};
DeviceResourceCache::DeviceResourceCache() : impl_(std::make_unique<Impl>()) {
    if (owner) {
        throw std::logic_error("duplicate device resource cache on rank thread");
    }
#ifndef INFINILM_HAS_FI_DECODE
    if (enabled()) {
        throw std::runtime_error("install flashinfer_decode_api.h in INFINI_ROOT/include and rebuild _native_v2");
    }
#endif
    owner = this;
}
DeviceResourceCache::~DeviceResourceCache() { owner = nullptr; }
DeviceResourceCache &DeviceResourceCache::current() {
    if (!owner) {
        throw std::logic_error("no rank resource cache");
    }
    return *owner;
}
bool DeviceResourceCache::enabled() const { return impl_->artifact && *impl_->artifact; }
void DeviceResourceCache::reset() {
#ifdef INFINILM_HAS_FI_DECODE
    impl_->active.reset();
    impl_->slots.clear();
#endif
}
void DeviceResourceCache::select(runtime::Runtime &rt, const runtime::Tensor &lengths, const runtime::Tensor &table, size_t tokens, size_t page, size_t physical_pages, size_t graph_width) {
#ifdef INFINILM_HAS_FI_DECODE
    if (!enabled()) {
        return;
    }
    auto &c = *impl_;
    c.active.reset();
    if (tokens != lengths->numel()) {
        return;
    }
    using D = runtime::DataType;
    using Dev = runtime::Device::Type;
    if (!tokens || !page || tokens > INT_MAX || page > INT_MAX || rt.device().type() != Dev::kNvidia || table->device().type() != Dev::kCpu || lengths->device().type() != Dev::kCpu || table->dtype() != D::kInt32 || lengths->dtype() != D::kInt32 || !table->is_contiguous() || !lengths->is_contiguous() || lengths->ndim() != 1 || table->ndim() != 2 || table->size(0) != tokens) {
        throw std::invalid_argument("invalid FlashInfer batch metadata");
    }
    if (!c.module) {
        auto m = std::make_shared<Impl::Module>();
        const char *path = std::getenv("INFINILM_V2_FLASHINFER_PROVIDER");
        m->lib = dlopen(path ? path : "libinfini_flashinfer_decode.so", RTLD_NOW | RTLD_LOCAL);
        if (!m->lib) {
            throw std::runtime_error(dlerror());
        }
        auto fn = reinterpret_cast<decltype(&infini_flashinfer_decode_v1)>(dlsym(m->lib, "infini_flashinfer_decode_v1"));
        if (!fn) {
            throw std::runtime_error("missing FlashInfer provider v1 interface");
        }
        m->api = fn();
        Impl::check(m->api->open(&m->handle, c.artifact, rt.device().index()));
        c.module = std::move(m);
    }
    size_t width = graph_width ? graph_width : 1;
    while (width < table->size(1)) {
        if (width > INT_MAX / 2) {
            throw std::overflow_error("FlashInfer page table width");
        }
        width *= 2;
    }
    if (width > INT_MAX / tokens || tokens > INT_MAX / 2) {
        throw std::overflow_error("FlashInfer index capacity");
    }
    c.rows = tokens;
    c.page = page;
    c.width = width;
    c.fixed = graph_width != 0;
    auto &s = c.slots[{c.rows, c.page, c.width, c.fixed}];
    if (!s) {
        s = std::make_shared<Impl::Slot>();
        s->module = c.module;
    }
    c.active = s;
    auto *n = reinterpret_cast<const int32_t *>(lengths->data()), *t = reinterpret_cast<const int32_t *>(table->data());
    c.offsets.assign(1, 0);
    c.ids.clear();
    c.last.resize(tokens);
    for (size_t r = 0; r < tokens; ++r) {
        if (n[r] <= 0) {
            throw std::invalid_argument("nonpositive FlashInfer KV length");
        }
        size_t count = (size_t(n[r]) - 1) / page + 1;
        if (count > table->size(1)) {
            throw std::invalid_argument("short FlashInfer page table");
        }
        auto *start = t + r * table->size(1);
        for (size_t j = 0; j < count; ++j) {
            if (start[j] < 0 || size_t(start[j]) >= physical_pages) {
                throw std::invalid_argument("FlashInfer physical page out of range");
            }
        }
        c.ids.insert(c.ids.end(), start, start + count);
        c.offsets.push_back(c.ids.size());
        c.last[r] = (n[r] - 1) % page + 1;
    }
    if (s->handle) {
        c.prepare();
    }
#endif
}
bool DeviceResourceCache::decode(runtime::Runtime &rt, const runtime::Tensor &q, const runtime::Tensor &k, const runtime::Tensor &v, const runtime::Tensor &out, float scale) {
    if (!enabled()) {
        return false;
    }
#ifdef INFINILM_HAS_FI_DECODE
    auto &c = *impl_;
    auto s = c.active;
    if (!s || q->dtype() != runtime::DataType::kBFloat16 || q->ndim() != 3 || k->ndim() != 4 || q->size(2) != 128 || k->size(3) != 128 || q->shape() != out->shape() || v->shape() != k->shape() || v->strides() != k->strides() || q->size(0) != size_t(c.rows) || k->size(1) != size_t(c.page) || k->dtype() != q->dtype() || out->dtype() != q->dtype() || v->dtype() != q->dtype() || q->stride(2) != 1 || out->stride(2) != 1 || k->stride(3) != 1) {
        throw std::invalid_argument("unsupported FlashInfer decode geometry (requires SM80 BF16 D128 NHD)");
    }
    if (!s->handle) {
        if (rt.isGraphRecording()) {
            throw std::logic_error("FlashInfer capture before warmup");
        }
        s->heads = q->size(1);
        s->kvheads = k->size(2);
        Impl::check(c.module->api->create(&s->handle, c.module->handle, rt.stream(), c.rows, s->heads, s->kvheads, c.page, c.rows * c.width));
        c.prepare();
    } else if (q->size(1) != size_t(s->heads) || k->size(2) != size_t(s->kvheads)) {
        throw std::invalid_argument("heterogeneous FlashInfer attention group");
    }
    auto view = [](const runtime::Tensor &t) {FiDecodeTensor a{};a.data=const_cast<std::byte*>(t->data());for(size_t j=0;j<t->ndim();++j){a.shape[j]=t->size(j);a.stride[j]=t->stride(j);}return a; };
    auto launch = [s, scale, view](const auto &q, const auto &k, const auto &v, const auto &out) { Impl::check(s->module->api->run(s->handle, view(q), view(k), view(v), view(out), scale)); };
    if (rt.isGraphRecording()) {
        using G = execution::graph::GraphTensor;
        rt.addGraphOperator(std::make_shared<execution::graph::RecordedCall>([launch, q = G(rt, q), k = G(rt, k), v = G(rt, v), out = G(rt, out)] { launch(q, k, v, out); }, true, false));
    } else {
        launch(q, k, v, out);
    }
    if (!c.launches++) {
        spdlog::info("V2 FlashInfer native decode active: rows={} q_heads={} kv_heads={} graph_slot={}", c.rows, s->heads, s->kvheads, c.fixed);
    }
    return true;
#else
    return false;
#endif
}
} // namespace infinilm::v2
