// Standalone host test: c++ -std=c++17 -pthread -Icsrc test/native/v2/execution_ring_test.cpp
#include "v2/engine/execution_ring.hpp"
#include <cassert>
#include <future>

using namespace infinilm::v2::engine;

template <class F>
void expect_invalid(F fn) {
    try {
        fn();
    } catch (const std::logic_error &) {
        return;
    }
    throw std::runtime_error("invalid execution accepted");
}

int main() {
    ExecutionRing<int> ring;
    StepPlan plan;
    plan.asynchronous = true;
    auto submit = [&](int value) { return ring.submit(plan, [value](int &slot) { slot = value; }); };
    auto collect = [&](ExecutionHandle h) { return ring.collect(h, [](int id) { return id; }); };
    expect_invalid([&] { collect({}); });
    auto first = submit(41);
    plan.source_rows = {0};
    expect_invalid([&] { submit(0); });
    plan.previous = first;

    std::promise<void> started, resume;
    auto waiting = std::async(std::launch::async, [&] {
        return ring.collect(first, [&](int &id) {
            started.set_value();
            resume.get_future().wait();
            return id;
        });
    });
    started.get_future().wait();
    auto second = submit(42);
    expect_invalid([&] { collect(first); });
    expect_invalid([&] { submit(0); }); // stale relay
    plan.previous = second;
    expect_invalid([&] { submit(0); }); // first copy still in flight
    resume.set_value();
    auto id = waiting.get();
    assert(id == 41);
    auto third = submit(43);
    expect_invalid([&] { collect(first); }); // recycled slot
    id = collect(second);
    assert(id == 42);
    id = collect(third);
    assert(id == 43);
    expect_invalid([&] { collect(third); });
    plan = {};
    auto sync = submit(44);
    id = collect(sync);
    assert(id == 44);
    plan.asynchronous = true;
    plan.source_rows = {0};
    plan.previous = sync;
    expect_invalid([&] { submit(0); });
}
