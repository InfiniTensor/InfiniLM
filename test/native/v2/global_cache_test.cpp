// Standalone native HCU test with the 1214 text config, real page-table
// addressing and synthetic, exactly representable per-row BF16 values.
#include "v2/models/deepseek_v41/global_cache.hpp"
#include <fstream>
#include <iostream>

using namespace infinilm;
using namespace infinilm::v2;
using namespace infinilm::v2::deepseek_v41;

int main(int argc, char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("expected config.json");
    }
    StatePlan plan(nlohmann::json::parse(std::ifstream(argv[1])).at("text_config"));
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner;
    rt.activate();
    using D = runtime::DataType;
    GlobalCache::Shape sizes{12, 6, 512, 128};
    if (sizes.bytes(plan) != (12 + 3 * 6) * (288 + 68)) {
        throw std::runtime_error("incorrect memory sizing");
    }
    GlobalCache cache(rt, plan, sizes);
    auto vec = [&] { return runtime::Tensor::empty(rt, {6}, D::kInt32); };
    auto a = vec(), b = vec(), ia = vec(), ib = vec();
    auto alloc = [&](size_t width) { return runtime::Tensor::empty(rt, {6, width}, D::kBFloat16); };
    auto x = alloc(512), k = alloc(128), y = alloc(512), z = alloc(128);
    auto step = [&] {
        cache.publish(rt, 2, a, x, k);
        cache.publish(rt, 20, b, x, k);
        cache.gather_kv(rt, 7, ia, y);
        cache.gather_keys(rt, 36, ib, z);
    };
    try {
        cache.publish(rt, 24, b, x, k);
        throw std::runtime_error("consumer write accepted");
    } catch (const std::invalid_argument &) {}
    auto prepare = [&](int iteration) {
        RequestState r;
        r.block_table = {iteration % 2, 4, 3, 5, 2};
        r.state_tables = {{0}, {2, iteration % 2}};
        auto map = [&](int ratio, runtime::Tensor &w, runtime::Tensor &read) {
            std::vector<int32_t> write_ids;
            for (int t = 0; t < 6; t++) {
                write_ids.push_back(StatePlan::global_row(r, ratio, t, 2));
            }
            rt.memcpyH2D(w->data(), write_ids.data(), w->nbytes(), false);
            std::reverse(write_ids.begin(), write_ids.end());
            rt.memcpyH2D(read->data(), write_ids.data(), read->nbytes(), false);
        };
        map(2, a, ia);
        map(1, b, ib);
        for (auto t : {x, k}) {
            std::vector<uint16_t> v(t->numel());
            for (size_t i = 0; i < v.size(); i++) {
                v[i] = 0x40c0 + 128 * ((i / t->size(1) + iteration) % 5);
            }
            rt.memcpyH2D(t->data(), v.data(), t->nbytes(), false);
        }
    };
    prepare(0);
    step();
    rt.syncStream();
    rt.startGraphRecording(true);
    step();
    auto graph = rt.stopGraphRecording();
    auto stats = graph->execution_report();
    if (stats.host_segments || stats.device_graph_segments != 1 || stats.operator_count != 6) {
        throw std::runtime_error("global cache graph not captured on device");
    }
    for (int j = 1; j <= 5; j++) {
        prepare(j);
        graph->run();
        rt.syncStream();
        for (auto t : {y, z}) {
            std::vector<uint16_t> v(t->numel());
            rt.memcpyD2H(v.data(), t->data(), t->nbytes());
            for (size_t i = 0; i < v.size(); i++) {
                const int src = 5 - i / t->size(1);
                uint16_t expected = t->size(1) == 512 && src % 2 == 0 ? 0 : 0x40c0 + 128 * ((src + j) % 5);
                if (v[i] != expected) {
                    throw std::runtime_error("incorrect source or stale packed data");
                }
            }
        }
    }
    std::cout << "PASS 5 packed cache replays, 2 sources, 2 consumers, 1:1 and 2:1 addresses\n";
}
