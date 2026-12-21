// Standalone HCU integration test: real scheduler and device graph, synthetic
// per-request values. Invoke with the DeepSeek V4.1 1214 config.json.
#include "v2/models/deepseek_v41/attention_ops.hpp"
#include "v2/models/deepseek_v41/global_cache.hpp"
#include "v2/models/deepseek_v41/scheduled_state.hpp"
#include "v2/scheduler/scheduler.hpp"
#include <fstream>
#include <iostream>

using namespace infinilm;
using namespace infinilm::v2;
using namespace infinilm::v2::deepseek_v41;

namespace infinilm::v2 {
struct SchedulerTestPeer {
    static void start(Scheduler &s) { s.scheduler_started_ = true; }
    static ScheduleBatch next(Scheduler &s) { return s.get_next_batch_to_run(); }
    static void complete(Scheduler &s, const ScheduleBatch &b) {
        std::vector<int64_t> tokens(b.requests.size(), 7);
        s.process_batch_result(b, tokens.data(), {}, {}, {});
    }
    static const StatePools &pools(Scheduler &s) { return s.cache_.states(); }
};
} // namespace infinilm::v2

static void check(bool ok, const char *msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

int main(int argc, char **argv) {
    check(argc == 2, "expected config.json");
    StatePlan plan(nlohmann::json::parse(std::ifstream(argv[1])).at("text_config"));
    constexpr size_t capacity = 6, width = 512;
    WindowLayout layout{plan.window, plan.window, 2, 2, capacity};
    // Deliberately unequal page sizes. A 3-token chunk straddles a pair.
    Scheduler scheduler(16, 4, 2, capacity, false, "fcfs", 3, plan.groups(2, 8, 2));
    using Peer = SchedulerTestPeer;
    Peer::start(scheduler);
    const auto &pools = Peer::pools(scheduler);
    auto owner = runtime::Runtime::create({runtime::Device::Type::kHygon, 0});
    auto &rt = *owner;
    rt.activate();
    using D = runtime::DataType;
    auto alloc = [&](runtime::Shape shape, D dtype) {
        auto t = runtime::Tensor::empty(rt, shape, dtype);
        rt.setDeviceMemory(t->data(), 0, t->nbytes());
        return t;
    };
    auto slots = alloc({capacity}, D::kInt32), pos = alloc({capacity}, D::kInt32);
    auto values = alloc({capacity, width}, D::kFloat32);
    auto gates = alloc(values->shape(), D::kFloat32);
    auto pooled = alloc(values->shape(), D::kFloat32);
    auto carry = alloc({2, 2, width}, D::kFloat32);
    // Distinct synthetic projections: test physical addressing independently
    // from the compressor result. Layers 7 and 36 consume sources 2 and 20.
    GlobalCache cache(rt, plan, {16 * 4, 8 * 2, width, 128});
    auto full = alloc(slots->shape(), D::kInt32), pairs = alloc(slots->shape(), D::kInt32);
    auto read_full = alloc(slots->shape(), D::kInt32), read_pair = alloc(slots->shape(), D::kInt32);
    for (auto t : {slots, full, pairs, read_full, read_pair}) {
        rt.setDeviceMemory(t->data(), 0xff, t->nbytes());
    }
    auto kv = alloc({capacity, width}, D::kBFloat16), keys = alloc({capacity, 128}, D::kBFloat16);
    auto y = alloc(kv->shape(), D::kBFloat16), z = alloc(keys->shape(), D::kBFloat16);
    auto run = [&] {
        pool_pairs(rt, values, gates, slots, pos, carry, pooled);
        cache.publish(rt, 2, pairs, kv, keys);
        cache.publish(rt, 20, full, kv, keys);
        cache.gather_kv(rt, 7, read_pair, y);
        cache.gather_keys(rt, 36, read_full, z);
    };
    run();
    rt.syncStream();
    rt.startGraphRecording(true);
    run();
    auto graph = rt.stopGraphRecording();
    auto report = graph->execution_report();
    check(!report.host_segments && report.device_graph_segments == 1 && report.operator_count == 7, "not a device graph");

    auto submit = [&](const char *id, size_t n, int64_t marker) {
        scheduler.submit(id, std::vector<int64_t>(n, marker), 6, {}, true, 0, 1, 1);
    };
    submit("a", 9, 100);
    submit("b", 5, 200);
    submit("c", 7, 300);
    ScheduledState state;
    size_t steps = 0, cross = 0, mixed = 0, finished = 0;
    std::vector<float> input(values->numel()), actual(input.size()), expected(input.size());
    std::vector<uint16_t> data(kv->numel()), index(keys->numel());
    while (finished < 4) {
        auto batch = Peer::next(scheduler);
        check(!batch.empty() && ++steps <= 48, "scheduler stalled");
        mixed += batch.num_decode_requests && batch.has_prefill();
        state.prepare(batch, layout, 4, 2);
        std::vector<int32_t> history(capacity, -1), compressed(capacity, -1);
        std::vector<uint16_t> expected_kv(data.size()), expected_keys(index.size());
        std::fill(expected.begin(), expected.end(), 0.f);
        for (size_t i = 0; i < batch.requests.size(); ++i) {
            const auto &req = *batch.requests[i];
            auto r = state.windows[i];
            // Store identity and position in separate quantization groups.
            // Keep 6 * 2^e exact for both E4M3 and UE8M0 scales.
            auto stamp = [&](auto dst, size_t n, int p) {
                check(p >= 0 && p <= 14, "test position outside exact range");
                std::fill_n(dst, 32, uint16_t(0x40c0 + 128 * (req.prompt_token_ids.front() / 100)));
                std::fill_n(dst + 32, n - 32, uint16_t(0x40c0 + 128 * (p - 6)));
            };
            cross += r.start % 2;
            for (int j = 0; j < r.rows; ++j) {
                auto t = r.offset + j;
                auto p = r.start + j;
                check(state.full_writes[t] == req.block_table.at(p / 4) * 4 + p % 4, "wrong full page");
                int pair = (p % 2) ? req.state_tables.at(1).at(p / 4) * 2 + p / 2 % 2 : -1;
                check(state.pair_writes[t] == pair, "partial pair exposed or wrong page");
                stamp(data.begin() + t * width, width, p);
                stamp(index.begin() + t * 128, 128, p);
                // Look behind the chunk boundary as well as at newly published rows.
                int prev = std::max(0, p - 1);
                history[t] = req.block_table.at(prev / 4) * 4 + prev % 4;
                stamp(expected_keys.begin() + t * 128, 128, prev);
                if (p > 0) {
                    int odd = (p % 2) ? p : prev;
                    compressed[t] = req.state_tables.at(1).at(odd / 4) * 2 + odd / 2 % 2;
                    stamp(expected_kv.begin() + t * width, width, odd);
                }
                float x = float(req.prompt_token_ids.front() + p);
                std::fill_n(input.begin() + t * width, width, x);
                if (p % 2) {
                    std::fill_n(expected.begin() + t * width, width, x - 0.5f);
                }
            }
        }
        for (size_t t = batch.input_token_count; t < capacity; ++t) {
            check(state.full_writes[t] == -1 && state.pair_writes[t] == -1 && state.slots[t] == -1 && state.positions[t] == -1, "writable padding");
        }
        rt.memcpyH2D(slots->data(), state.slots.data(), slots->nbytes(), false);
        rt.memcpyH2D(pos->data(), state.positions.data(), pos->nbytes(), false);
        rt.memcpyH2D(values->data(), input.data(), values->nbytes(), false);
        rt.memcpyH2D(kv->data(), data.data(), kv->nbytes(), false);
        rt.memcpyH2D(keys->data(), index.data(), keys->nbytes(), false);
        rt.memcpyH2D(full->data(), state.full_writes.data(), full->nbytes(), false);
        rt.memcpyH2D(pairs->data(), state.pair_writes.data(), pairs->nbytes(), false);
        rt.memcpyH2D(read_full->data(), history.data(), read_full->nbytes(), false);
        rt.memcpyH2D(read_pair->data(), compressed.data(), read_pair->nbytes(), false);
        graph->run();
        if (steps == 1) {
            check(scheduler.abort("a") && pools.available(0) == 1, "in-flight slot released");
        }
        rt.syncStream();
        rt.memcpyD2H(actual.data(), pooled->data(), pooled->nbytes());
        check(actual == expected, "wrong pair or stale carry");
        rt.memcpyD2H(data.data(), y->data(), y->nbytes());
        rt.memcpyD2H(index.data(), z->data(), z->nbytes());
        check(data == expected_kv && index == expected_keys, "stale FP4 state across scheduled batches");
        Peer::complete(scheduler, batch);
        for (const auto &e : scheduler.poll(64, 0)) {
            if (e.finished) {
                check(e.finish_reason == (steps == 1 ? "abort" : "length"), "wrong terminal event");
                ++finished;
            }
        }
        if (steps == 1) {
            check(pools.available(0) == 2 && pools.available(1) == 8, "abort leak");
            submit("a", 4, 400);
        }
    }
    check(cross && mixed, "missing split-pair or mixed coverage");
    check(pools.available(0) == 2 && pools.available(1) == 8 && scheduler.stats().at("free_blocks") == 16, "lease leak");
    std::cout << "PASS " << steps << " graph steps, " << cross << " carry reads, " << mixed << " mixed, " << finished << " terminals\n";
}
