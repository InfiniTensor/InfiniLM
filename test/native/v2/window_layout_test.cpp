#include "v2/engine/window_layout.hpp"
#include "v2/scheduler/cache_manager.hpp"

using namespace infinilm::v2;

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

int main() {
    CacheManager pool(10, 2, false, {{StateGroup::Kind::RequestSlot, 2}});
    auto a = std::make_shared<RequestState>(), b = std::make_shared<RequestState>();
    for (auto r : {a, b}) {
        r->max_new_tokens = 1;
        r->prompt_token_ids.resize(10);
        check(pool.extend(*r, 10));
    }
    WindowLayout layout{3, 4, 2, 3, 16};
    a->num_computed_tokens = 9;
    b->num_computed_tokens = 1;
    ScheduleBatch batch{{a, b}, {10, 10}, 0, 1, 10};
    auto runs = layout.build(batch, 0, {8, 0});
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
