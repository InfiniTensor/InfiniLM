// Standalone HCU test. Link against a V2 runtime and an InfiniOps build
// containing gated_pair_pool, sparse_latent_attention, copy and fill.
#include "v2/models/deepseek_v41/attention_ops.hpp"
#include <iostream>

using namespace infinilm;
using namespace infinilm::v2::deepseek_v41;

int main() {
    auto runtime = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *runtime;
    rt.activate();
    using D = runtime::DataType;
    auto alloc = [&](runtime::Shape s, D dtype) {
        auto t = runtime::Tensor::empty(rt, s, dtype);
        rt.setDeviceMemory(t->data(), 0, t->nbytes());
        return t;
    };
    constexpr size_t width = 512;
    auto q = alloc({3, 8, width}, D::kBFloat16);
    auto kv = alloc({2, 1, width}, D::kBFloat16);
    auto ids = alloc({3, 1, 128}, D::kInt32);
    auto sink = alloc({8}, D::kFloat32);
    auto out = alloc(q->shape(), D::kBFloat16);
    auto v = alloc({3, width}, D::kFloat32);
    auto gate = alloc(v->shape(), D::kFloat32);
    auto result = alloc(v->shape(), D::kFloat32);
    auto slots = alloc({3}, D::kInt32);
    auto pos = alloc({3}, D::kInt32);
    auto carry = alloc({2, 2, width}, D::kFloat32);
    auto step = [&] {
        pool_pairs(rt, v, gate, slots, pos, carry, result);
        sparse_attention(rt, q, kv, ids, sink, out);
    };
    std::vector<uint16_t> latent(2 * width, 0x4000);
    std::fill_n(latent.begin(), width, 0x3f80);
    rt.memcpyH2D(kv->data(), latent.data(), kv->nbytes(), false);
    auto prepare = [&](int i) {
        std::vector<int32_t> indices(ids->numel(), -1);
        indices[0] = i % 2;
        indices[128] = 1 - i % 2;
        int32_t slot[] = {i % 2, i % 2, -1}, position[] = {2 * i, 2 * i + 1, 0};
        std::vector<float> values(3 * width, i + 1.f);
        std::fill_n(values.begin(), width, i + 3.f);
        rt.memcpyH2D(v->data(), values.data(), v->nbytes(), false);
        rt.memcpyH2D(slots->data(), slot, slots->nbytes(), false);
        rt.memcpyH2D(pos->data(), position, pos->nbytes(), false);
        rt.memcpyH2D(ids->data(), indices.data(), ids->nbytes(), false);
    };
    auto verify = [&](int i) {
        rt.syncStream();
        std::vector<float> p(result->numel());
        std::vector<uint16_t> y(out->numel());
        rt.memcpyD2H(p.data(), result->data(), result->nbytes());
        rt.memcpyD2H(y.data(), out->data(), out->nbytes());
        for (size_t k = 0; k < p.size(); ++k) {
            if (p[k] != (k / width == 1 ? i + 2.f : 0.f)) {
                throw std::runtime_error("stale pooled row");
            }
        }
        for (size_t k = 0; k < y.size(); ++k) {
            auto row = k / (8 * width);
            if (y[k] != (row == 2 ? 0 : row == size_t(i % 2) ? 0x3f00
                                                             : 0x3f80)) {
                throw std::runtime_error("incorrect sparse output");
            }
        }
    };
    prepare(0);
    step();
    verify(0);
    rt.startGraphRecording(true);
    step();
    auto graph = rt.stopGraphRecording();
    auto report = graph->execution_report();
    if (report.host_segments || !report.device_graph_segments || report.operator_count != 2) {
        throw std::runtime_error("not a device graph");
    }
    for (int i = 1; i <= 5; ++i) {
        prepare(i);
        graph->run();
        verify(i);
    }
    std::cout << "PASS eager + 5 replays, " << report.operator_count << " ops, " << report.device_graph_segments << " device segments, no host replay\n";
}
