// Native HCU replay: change selection bias without letting it change the
// weights. Reuse the 1214 gate shape; no expert matrices required.
#include "v2/models/deepseek_v41/text_router.hpp"
#include <fstream>
#include <iostream>
using namespace infinilm;
using namespace infinilm::v2::deepseek_v41;
int main(int argc, char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("expected config.json");
    }
    auto text = nlohmann::json::parse(std::ifstream(argv[1])).at("text_config");
    TextRouter router(text);
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner;
    rt.activate();
    using D = runtime::DataType;
    auto logits = runtime::Tensor::empty(rt, {2, 384}, D::kFloat32);
    auto weights = runtime::Tensor::empty(rt, {2, 6}, D::kFloat32);
    auto ids = runtime::Tensor::empty(rt, {2, 6}, D::kInt32);
    auto bias = runtime::Tensor::empty(rt, {384}, D::kFloat32);
    rt.setDeviceMemory(logits->data(), 0, logits->nbytes());
    auto prepare = [&](int offset) {
        std::vector<float> b(384, 0.f);
        for (int j = 0; j < 6; j++) {
            b[(j + offset) % 384] = float(6 - j);
        }
        rt.memcpyH2D(bias->data(), b.data(), bias->nbytes(), false);
    };
    auto step = [&] { router.select(rt, logits, bias, weights, ids); };
    prepare(0);
    step();
    rt.syncStream();
    rt.startGraphRecording(true);
    step();
    auto graph = rt.stopGraphRecording();
    auto report = graph->execution_report();
    if (report.host_segments || report.device_graph_segments != 1 || report.operator_count != 1) {
        throw std::runtime_error("text gate capture failed");
    }
    for (int offset : {127, 258, 381, 0}) {
        prepare(offset);
        graph->run();
        rt.syncStream();
        int selected[12];
        float actual[12];
        rt.memcpyD2H(selected, ids->data(), ids->nbytes());
        rt.memcpyD2H(actual, weights->data(), weights->nbytes());
        for (int j = 0; j < 12; j++) {
            if (selected[j] != (offset + j % 6) % 384 || !(std::abs(actual[j] - .25f) < 1.e-6f)) {
                throw std::runtime_error("incorrect biased selection or weights");
            }
        }
    }
    std::cout << "PASS 4 text gate replays, 384 experts, 6 selected, scale 1.5\n";
}
