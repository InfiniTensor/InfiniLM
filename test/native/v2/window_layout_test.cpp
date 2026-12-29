#include "v2/engine/window_layout.hpp"
#include "v2/models/deepseek_v41/state_plan.hpp"
#include "v2/scheduler/cache_manager.hpp"

#include <fstream>
#include <iostream>

using namespace infinilm::v2;
using deepseek_v41::StatePlan;

static void check(bool ok) {
    if (!ok) {
        throw std::runtime_error("window state invariant failed");
    }
}

template <class F>
static void rejects(F f) {
    try {
        f();
    } catch (const std::invalid_argument &) { return; }
    throw std::runtime_error("invalid state accepted");
}

int main(int argc, char **argv) {
    if (argc == 2) {
        const auto text = nlohmann::json::parse(std::ifstream(argv[1])).at("text_config");
        const StatePlan plan(text);
        for (const auto &l : plan.layers) {
            std::cout << l.ratio << " " << l.kv_source << " " << l.index_source << "\n";
        }
        return 0;
    }

    nlohmann::json cfg = {{"num_hidden_layers", 6}, {"sliding_window", 3}, {"compress_ratios", {0, 2, 2, 1, 1, 1, 0}}, {"kv_source_layer_ids", {1, 3}}, {"index_source_layer_ids", {1, 3, 4}}, {"candidate_source_layer_id", 3}};
    StatePlan plan(cfg);
    check(StatePlan::pair_pages(2304, 32, 64, 147456) == 1168);
    check(StatePlan::pair_pages(16384, 1, 64, 1048576) == 8192);
    check(StatePlan::pair_pages(5, 12, 4, 20) == 5);
    check(StatePlan::pair_pages(100, 3, 4, 9) == 3);
    for (std::size_t page : {1, 3, 4, 8}) {
        const StateGroup pair{StateGroup::Kind::CompletedGroups, 100, page, 2};
        for (std::size_t a = 1; a <= 32; ++a) {
            for (std::size_t b = 1; b <= 32; ++b) {
                const auto pages = 2 + (a - 1) / page + (b - 1) / page;
                const auto bound = StatePlan::pair_pages(pages, 2, page, std::max({a, b, std::size_t(2)}));
                check(pair.pages(a) + pair.pages(b) <= bound && bound <= pages);
            }
        }
    }
    check(plan.layers.size() == 6 && plan.layers[0].index_source == -1);
    check(plan.layers[2].kv_source == 1 && plan.layers[5].kv_source == 3 && plan.layers[5].index_source == 4);
    cfg["kv_source_layer_ids"] = {1};
    rejects([&] { StatePlan bad(cfg); });
    cfg["kv_source_layer_ids"] = {1, 1, 3};
    rejects([&] { StatePlan bad(cfg); });

    CacheManager pool(10, 2, false, plan.groups(2, 6, 2));
    auto a = std::make_shared<RequestState>(), b = std::make_shared<RequestState>();
    for (auto r : {a, b}) {
        r->max_new_tokens = 1;
        r->prompt_token_ids.resize(10);
        check(pool.extend(*r, 10));
    }
    for (size_t i = 0; i < 10; ++i) {
        check(plan.global_row(*a, 1, i, 2) != plan.global_row(*b, 1, i, 2));
        const auto pair = plan.global_row(*a, 2, i, 2);
        check((pair < 0) == (i % 2 == 0));
        if (pair >= 0) {
            check(pair != plan.global_row(*b, 2, i, 2));
        }
    }
    WindowLayout layout{plan.window, 4, 2, 3, 16};
    a->num_computed_tokens = 9;
    b->num_computed_tokens = 1;
    ScheduleBatch batch{{a, b}, {10, 10}, 0, 1, 10};
    auto runs = layout.build(batch, plan.slot_group, {8, 0});
    check(layout.length(runs[0], 0) == 2 && layout.index(runs[0], 0, 0, 1) == 2);
    check(layout.history_src(runs[0], 1) == layout.zero_row());
    check(layout.length(runs[2], 0) == 0 && layout.commit_loc(runs[2], 0) == -1);
    check(layout.index(runs[1], 1, 0, 1) == 5 && layout.index(runs[1], 1, 1, 1) == layout.write_loc(1));
    for (int i = 0; i < 9; ++i) {
        check(layout.commit_loc(runs[1], i) == (i < 5 ? -1 : 4 * runs[1].slot + (1 + i) % 4));
    }
    batch.requests[1] = a;
    rejects([&] { layout.build(batch, 0); });
    rejects([&] { WindowLayout{3, 2, 1, 1, 1}.validate(); });
    rejects([&] { WindowLayout{3, 4, INT32_MAX, 1, 1}.validate(); });
    auto idle = layout.build({}, 0);
    check(layout.history_src(idle[0], 2) == layout.zero_row());
    pool.release(*a);
    a->num_computed_tokens = 0;
    check(pool.extend(*a, 1));
    auto fresh = layout.build(ScheduleBatch{{a}, {1}, 0, 0, 1}, 0);
    check(layout.history_src(fresh[0], 2) == layout.zero_row() && layout.index(fresh[0], 0, 0, 1) == -1);
}
