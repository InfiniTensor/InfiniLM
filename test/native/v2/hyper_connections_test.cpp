// Native HCU, one shared coefficient buffer with a deliberate one-step delay.
#include "v2/models/deepseek_v41/hyper_connections.hpp"
#include <iostream>
using namespace infinilm;
using namespace infinilm::v2::deepseek_v41;
int main() {
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner;
    rt.activate();
    using D = runtime::DataType;
    auto zeros = [&](runtime::Shape s, D type = D::kFloat32) {
        auto v = runtime::Tensor::empty(rt, s, type);
        rt.setDeviceMemory(v->data(), 0, v->nbytes());
        return v;
    };
    constexpr int d = 65;
    auto residual = zeros({1, 4, d}, D::kBFloat16);
    auto input = zeros({1, d}, D::kBFloat16);
    auto branch = zeros({1, d}, D::kBFloat16);
    auto output = zeros({1, 4, d}, D::kBFloat16);
    auto next = zeros({1, d}, D::kBFloat16);
    auto coeff = zeros({1, 24});
    HyperConnections hc{zeros({24, 4 * d}), zeros({3}), zeros({24}), 1.e-20f, 1.e-6f, 20};
    std::vector<uint16_t> values(4 * d);
    for (int i = 0; i < 4; i++) {
        std::fill_n(values.data() + i * d, d, 0x3f80 + i * 128);
    }
    rt.memcpyH2D(residual->data(), values.data(), residual->nbytes(), false);
    rt.memcpyH2D(branch->data(), values.data(), branch->nbytes(), false);
    auto step = [&] {
        hc.begin(rt, residual, coeff, input, coeff);
        hc.finish(rt, residual, coeff, branch, output);
        hc.collapse(rt, output, coeff, next);
    };
    auto prepare = [&](int i) {
        float mix[24] = {};
        mix[i] = 1;
        rt.memcpyH2D(coeff->data(), mix, sizeof(mix), false);
    };
    auto check = [&](runtime::Tensor &t, uint16_t expected) {
        std::vector<uint16_t> y(t->numel());
        rt.memcpyD2H(y.data(), t->data(), t->nbytes());
        if (!std::all_of(y.begin(), y.end(), [&](auto v) { return v == expected; })) {
            throw std::runtime_error("incorrect delayed mHC");
        }
    };
    prepare(0);
    step();
    rt.syncStream();
    rt.startGraphRecording(true);
    step();
    auto graph = rt.stopGraphRecording();
    auto report = graph->execution_report();
    if (report.host_segments || report.device_graph_segments != 1 || report.operator_count != 4) {
        throw std::runtime_error("incorrect mHC capture");
    }
    for (int i = 0; i < 4; i++) {
        prepare(i);
        graph->run();
        rt.syncStream();
        check(input, 0x3f80 + i * 128);
        check(output, 0x4098); // 1 + mean(1,2,4,8)
        check(next, 0x4118);   // 4 * (0.5 + eps) * 4.75
    }
    std::cout << "PASS 4 delayed mHC replays, shared coefficient buffer\n";
}
