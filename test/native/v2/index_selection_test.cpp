// Standalone native HCU test against 1214's index-source topology with
// reduced budgets, to exercise both levels in a small deterministic graph.
#include "v2/models/deepseek_v41/index_selection.hpp"
#include <fstream>
#include <iostream>
using namespace infinilm;
using namespace infinilm::v2::deepseek_v41;
int main(int argc, char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("expected config.json");
    }
    auto text = nlohmann::json::parse(std::ifstream(argv[1])).at("text_config");
    text["index_topk"] = 3;
    text["candidate_block_size"] = 2;
    text["candidate_topk_blocks"] = 2;
    StatePlan plan(text);
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner;
    rt.activate();
    using D = runtime::DataType;
    IndexSelection sel(rt, plan, text, 1);
    auto full = runtime::Tensor::empty(rt, {1, 8}, D::kFloat32);
    auto compact = runtime::Tensor::empty(rt, {1, 4}, D::kFloat32);
    auto len = runtime::Tensor::empty(rt, {1}, D::kInt32);
    float scores[] = {8, 7, 6, 5, 4, 3, 2, 1}, rescored[] = {0, 1, 2, 3};
    auto prepare = [&](int n) {
        rt.memcpyH2D(len->data(), &n, sizeof(n), false);
    };
    rt.memcpyH2D(full->data(), scores, sizeof(scores), false);
    rt.memcpyH2D(compact->data(), rescored, sizeof(rescored), false);
    auto step = [&] {
        sel.select(rt, 20, full, len, false);
        sel.select(rt, 24, compact, len, true);
    };
    prepare(8);
    step();
    rt.syncStream();
    rt.startGraphRecording(true);
    step();
    auto graph = rt.stopGraphRecording();
    auto report = graph->execution_report();
    if (report.host_segments || report.device_graph_segments != 1 || report.operator_count != 3) {
        throw std::runtime_error("selection graph not captured");
    }
    for (auto n : {8, 7, 1, 0, 5, 4, 8}) {
        prepare(n);
        graph->run();
        rt.syncStream();
        std::vector<int> got(3), expected;
        rt.memcpyD2H(got.data(), sel.positions()->data(), sel.positions()->nbytes());
        for (int i = 0; i < n; i++) {
            if (i < 2 || i / 2 == (n - 1) / 2) {
                expected.push_back(i);
            }
        }
        if (expected.size() > 3) {
            expected.erase(expected.begin());
        }
        expected.resize(3, -1);
        if (got != expected) {
            throw std::runtime_error("stale or noncausal index selections");
        }
    }
    std::cout << "PASS 7 two-level selections in one device graph\n";
}
