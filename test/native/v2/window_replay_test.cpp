// Standalone HCU replay test. See deepseek_attention_test.cpp; additionally
// enable rolling_window_map and ring_exchange in the InfiniOps build.
#include "v2/engine/window_workspace.hpp"
#include "v2/models/deepseek_v41/attention_ops.hpp"
#include <cstring>
#include <iostream>

using namespace infinilm;
using namespace infinilm::v2;

int main() {
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner;
    rt.activate();
    using D = runtime::DataType;
    constexpr int width = 512, rows = 7;
    WindowLayout layout{3, 3, 3, 3, rows};
    WindowWorkspace ws(rt, layout, width);
    auto alloc = [&](runtime::Shape s, D dtype) {
        auto t = runtime::Tensor::empty(rt, s, dtype);
        rt.setDeviceMemory(t->data(), 0, t->nbytes());
        return t;
    };
    auto q = alloc({rows, 1, width}, D::kBFloat16);
    auto out = alloc(q->shape(), D::kBFloat16);
    auto ring = alloc({9, 1, width}, D::kBFloat16);
    auto sink = alloc({1}, D::kFloat32);
    auto step = [&] {
        ws.prepare(rt);
        auto &kv = ws.stage(rt, ring);
        deepseek_v41::sparse_attention(rt, q, kv, ws.indices(), sink, out);
    };
    // One varying request set, including an idle replica, two wraps within
    // one chunk, slot reuse after cancellation, and a changed history floor.
    std::vector<std::vector<WindowRun>> trace = {
        {{2, 0, 5, 0, 0}, {0, 0, 2, 5, 0}},
        {{0, 2, 1, 0, 0}, {2, 5, 2, 1, 0}},
        {},
        {{2, 7, 7, 0, 0}},
        {{2, 0, 1, 0, 0}, {1, 0, 2, 1, 0}, {0, 3, 1, 3, 2}},
        {{1, 2, 2, 0, 0}, {0, 4, 1, 2, 2}}};
    auto encode = [](float x) {
        uint32_t bits;
        std::memcpy(&bits, &x, sizeof(x));
        return uint16_t(bits >> 16);
    };
    auto decode = [](uint16_t x) {
        uint32_t bits = uint32_t(x) << 16;
        float y;
        std::memcpy(&y, &bits, sizeof(y));
        return y;
    };
    std::vector<uint16_t> cache(9), current(rows * width), got(rows * width);
    auto upload = [&](std::vector<WindowRun> runs, int i) {
        runs.resize(layout.groups);
        rt.memcpyH2D(ws.descriptors()->data(), runs.data(), ws.descriptors()->nbytes(), false);
        for (int t = 0; t < rows; t++) {
            std::fill_n(current.data() + t * width, width, encode(i * rows + t + 1));
        }
        rt.memcpyH2D(ws.current()->data(), current.data(), ws.current()->nbytes(), false);
    };
    upload({}, 0);
    step();
    rt.syncStream();
    rt.startGraphRecording(true);
    step();
    auto graph = rt.stopGraphRecording();
    const auto report = graph->execution_report();
    if (report.host_segments || report.device_graph_segments != 1 || report.operator_count != 3) {
        throw std::runtime_error("window graph not captured on device");
    }
    for (size_t i = 0; i < trace.size(); ++i) {
        upload(trace[i], i);
        graph->run();
        rt.syncStream();
        rt.memcpyD2H(got.data(), out->data(), out->nbytes());
        float expected[rows] = {};
        for (auto r : trace[i]) {
            for (int j = 0; j < r.rows; ++j) {
                const int pos = r.start + j, t = r.offset + j, n = std::min(layout.window, pos - r.floor + 1);
                cache[r.slot * 3 + pos % 3] = current[t * width];
                for (int k = 0; k < n; k++) {
                    expected[t] += decode(cache[r.slot * 3 + (pos - k) % 3]) / (n + 1);
                }
            }
        }
        for (size_t k = 0; k < got.size(); k++) {
            auto ref = expected[k / width];
            if (!(std::abs(decode(got[k]) - ref) <= 0.004f * ref)) {
                throw std::runtime_error("window output mismatch: step " + std::to_string(i) + " row " + std::to_string(k / width));
            }
        }
    }
    std::cout << "PASS " << trace.size() << " rolling window replays, three ops in one device graph\n";
}
