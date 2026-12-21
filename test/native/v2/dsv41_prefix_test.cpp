// HCU state-only test. Restore a prefix across a wrapped 128-token window
// and a partial page in each compressed pool, without loading weights.
#include "v2/models/deepseek_v41/decoder_cache.hpp"
#include "v2/scheduler/cache_manager.hpp"
#include <fstream>
#include <iostream>

using namespace infinilm;
using namespace infinilm::v2;
using namespace infinilm::v2::deepseek_v41;

int main(int argc, char **argv) {
    if (argc != 2) {
        throw std::invalid_argument("expected config.json");
    }
    const auto c = nlohmann::json::parse(std::ifstream(argv[1])).at("text_config");
    StatePlan plan(c);
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner->activate();
    const size_t n = plan.window + 5, capacity = plan.window + 2;
    const size_t page = 16, pages = (n + page - 1) / page, pairs = (n / 2 + page - 1) / page;
    CacheManager manager(2 * pages, page, false, plan.groups(2, 2 * pairs, page));
    RequestState a, b;
    for (auto r : {&a, &b}) {
        r->prompt_token_ids.resize(n);
        r->max_new_tokens = 1;
        if (!manager.extend(*r, n)) {
            throw std::runtime_error("allocation failed");
        }
    }
    // Change physical page order independently of the source.
    std::reverse(b.block_table.begin(), b.block_table.end());
    std::reverse(b.state_tables[1].begin(), b.state_tables[1].end());
    a.num_computed_tokens = a.num_committed_tokens = n;
    std::vector<DecoderLayer> layers(plan.layers.size());
    for (size_t i = 0; i < layers.size(); i++) {
        layers[i].index = int(i);
    }
    WindowLayout layout{plan.window, int(capacity), 2, 2, 2};
    DecoderCache cache(rt, c, layout, page, page, {2 * page * pages, 2 * page * pairs, 512, 128}, std::move(layers), std::nullopt);
    cache.submitted(a, n);
    auto verify = [&](runtime::Tensor t, auto destination, bool after) {
        const auto stride = t->nbytes() / t->size(0);
        std::vector<uint8_t> expected(t->nbytes(), 0);
        for (size_t i = 0; i < t->size(0) / 2; ++i) {
            auto v = uint8_t(i % 251 + 1);
            std::fill_n(expected.begin() + i * stride, stride, v);
            if (after) {
                auto row = destination(i);
                if (row >= 0) {
                    std::fill_n(expected.begin() + size_t(row) * stride, stride, v);
                }
            }
        }
        if (!after) {
            rt.memcpyH2D(t->data(), expected.data(), expected.size(), false);
        } else {
            std::vector<uint8_t> actual(expected.size());
            rt.memcpyD2H(actual.data(), t->data(), actual.size());
            if (actual != expected) {
                throw std::runtime_error("prefix changed live or unused rows");
            }
        }
    };
    for (bool after : {false, true}) {
        if (after) {
            cache.copy_prefix(rt, a, b);
        }
        for (const auto &l : cache.layers) {
            auto live_row = [&](size_t i) {
                auto last = n - 1 - (n - 1 - i) % capacity;
                return last >= n - plan.window ? int(i + capacity) : -1;
            };
            verify(l.attention.ring, live_row, after);
            auto spec = plan.layers[l.index];
            if (spec.kv_source != l.index) {
                continue;
            }
            auto map = [&](size_t i) {
                if (i >= n / spec.ratio) {
                    return -1;
                }
                return int(StatePlan::global_row(b, spec.ratio, (i + 1) * spec.ratio - 1, page));
            };
            verify(cache.global.packed_kv(l.index), map, after);
            verify(cache.global.packed_keys(l.index), map, after);
            if (spec.ratio == 2) {
                verify(l.attention.carry, [](size_t) { return 1; }, after);
            }
        }
    }
    manager.release(a);
    manager.release(b);
    std::cout << "Wrapped prefix passed: " << n << " tokens, " << plan.layers.size() << " layers\n";
}
