#include "v2/scheduler/replica_batch.hpp"
#include "v2/scheduler/scheduler.hpp"

#include <stdexcept>

namespace infinilm::v2 {

// Drive one scheduler step at a time, without an event loop or GPU worker.
struct SchedulerTestPeer {
    static void start(Scheduler &s, size_t decoding) {
        s.scheduler_started_ = true;
        for (size_t i = 0; i < decoding; ++i) {
            auto r = std::make_shared<RequestState>();
            r->request_id = "decode-" + std::to_string(i);
            r->prompt_token_ids = {1};
            r->generated_token_ids = {2};
            r->num_computed_tokens = r->num_committed_tokens = 1;
            r->max_new_tokens = 4;
            r->status = RequestState::Status::kRunning;
            if (!s.cache_.extend(*r, 1)) {
                throw std::logic_error("invalid test fixture");
            }
            s.requests_.emplace(r->request_id, r);
            s.running_batch_.push_back(r);
        }
    }

    static void set_replicas(Scheduler &s, size_t n) { s.dp_size_ = n; }
    static ScheduleBatch next(Scheduler &s) { return s.get_next_batch_to_run(); }
    static void complete(Scheduler &s, const ScheduleBatch &b) {
        std::vector<int64_t> tokens(b.requests.size(), 1);
        s.process_batch_result(b, tokens.data(), {}, {}, {});
    }
};

} // namespace infinilm::v2

using namespace infinilm::v2;

static void require(bool condition, const char *message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

static void submit(Scheduler &s, const char *id, size_t length) {
    s.submit(id, std::vector<int64_t>(length, 1), 1, {}, true, 0, 1, 1);
}

static void test_replica_batches() {
    Scheduler s(32, 4, 8, 64, true, "fcfs", 0);
    SchedulerTestPeer::start(s, 0);
    SchedulerTestPeer::set_replicas(s, 2);
    for (int i = 0; i < 3; ++i) {
        submit(s, std::to_string(i).c_str(), 9);
        auto b = SchedulerTestPeer::next(s);
        auto parts = split_replicas(b, 2);
        const auto active = i % 2;
        const auto &idle = parts[1 - active];
        require(parts[active].original_rows == std::vector<size_t>{0}, "round-robin request owner");
        require(parts[active].batch.input_token_count == (i == 2 ? 1 : 9), "only the original replica can reuse this prefix");
        require(idle.original_rows.empty() && !idle.batch.input_token_count, "idle row must not enter MoE");
        require(idle.batch.empty() && idle.batch.ends.empty(), "idle replicas must not reserve a KV row");
        SchedulerTestPeer::complete(s, b);
    }

    ReplicaBatch idle;
    pad_replica_decode(idle, 4, 32);
    require(idle.original_rows.empty() && idle.batch.ends == std::vector<size_t>{1, 2, 3, 4}, "idle decode must use disjoint scratch slots");
    require(!idle.batch.has_prefill() && idle.batch.input_token_count == 4 && idle.batch.requests.back()->block_table.at(0) == 32, "private decode padding page");
    ReplicaBatch active;
    auto real = std::make_shared<RequestState>();
    real->block_table = {7};
    active.batch.requests = {real};
    active.batch.num_decode_requests = active.batch.input_token_count = 1;
    active.batch.ends = {3};
    active.original_rows = {2};
    pad_replica_decode(active, 2, 32);
    require(active.original_rows == std::vector<size_t>{2} && active.batch.ends == std::vector<size_t>{3, 1} && active.batch.requests.front() == real && real->block_table.at(0) == 7, "padding must preserve real rows and result mapping");

    ScheduleBatch mixed;
    mixed.num_decode_requests = 2;
    mixed.ends = {5, 9, 12, 7};
    for (size_t owner : {1, 0, 0, 1}) {
        auto r = std::make_shared<RequestState>();
        r->replica = owner;
        r->num_computed_tokens = 4;
        mixed.requests.push_back(r);
    }
    const auto parts = split_replicas(mixed, 2);
    require(parts[0].original_rows == std::vector<size_t>{1, 2} && parts[1].original_rows == std::vector<size_t>{0, 3}, "row restoration");
    require(parts[0].batch.input_token_count == 9 && parts[1].batch.input_token_count == 4, "unequal token counts");
    require(parts[0].batch.num_decode_requests == 1 && parts[1].batch.num_decode_requests == 1, "decode-first order");
}

static void test_rectangular_workspace() {
    Scheduler s(128, 4, 8, 16, false, "fcfs", 4, {}, {16, 4});
    SchedulerTestPeer::start(s, 0);
    // One prompt plus eight feedback tokens, aligned up from 9 to 12.
    // Both rows have plenty of KV but their rectangular workspace needs 24.
    s.submit("long", {1}, 9, {1}, false, 0, 1, 1);
    submit(s, "deferred", 1);
    auto first = SchedulerTestPeer::next(s);
    require(first.requests.size() == 1 && s.stats().at("workspace_deferrals") == 1 && s.stats().at("free_blocks") == 127,
            "reserve output growth before attaching a waiting row");
    SchedulerTestPeer::complete(s, first);
    auto second = SchedulerTestPeer::next(s);
    require(second.requests.front()->request_id == "deferred", "early EOS releases workspace");
    SchedulerTestPeer::complete(s, second);
    submit(s, "a", 8);
    submit(s, "b", 8);
    auto partial = SchedulerTestPeer::next(s);
    SchedulerTestPeer::complete(s, partial);
    auto exact = SchedulerTestPeer::next(s);
    require(exact.requests.size() == 2 && s.stats().at("workspace_peak_cells") == 16,
            "allow exact fit with a partially prefetched row");
    SchedulerTestPeer::complete(s, exact);
    s.abort("b");
    submit(s, "after-abort", 16);
    auto resumed = SchedulerTestPeer::next(s);
    require(resumed.requests.size() == 1 && resumed.requests.front()->request_id == "after-abort",
            "aborted partial prefill must not retain workspace");
    bool rejected = false;
    try {
        submit(s, "overflow", 17);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    require(rejected, "do not queue a row that can never run alone");
}

int main() {
    test_rectangular_workspace();
    test_replica_batches();
    for (const size_t output : {32, 2048}) {
        Scheduler s(828, 64, 32, 65536, false, "fcfs", 0);
        SchedulerTestPeer::start(s, 0);
        for (int i = 0; i < 32; ++i) {
            s.submit(std::to_string(i), std::vector<int64_t>(2048, 1), output, {}, true, 0, 1, 1);
        }
        const auto b = SchedulerTestPeer::next(s);
        require(b.requests.size() == (output == 32 ? 25 : 12), "admission must depend on the output budget");
        SchedulerTestPeer::complete(s, b);
        s.abort("0");
        auto next = SchedulerTestPeer::next(s);
        require(next.has_prefill() && next.requests.size() == b.requests.size(), "abort must release growth budget");
    }
    {
        Scheduler s(4, 4, 4, 8, false, "fcfs", 2);
        SchedulerTestPeer::start(s, 0);
        for (auto id : {"a", "b", "c"}) {
            s.submit(id, std::vector<int64_t>(5, 1), 4, {}, true, 0, 1, 1);
        }
        for (int i = 0; i < 20 && s.stats().at("generated_tokens") < 12; ++i) {
            auto b = SchedulerTestPeer::next(s);
            require(!b.empty(), "chunk admission must make progress");
            SchedulerTestPeer::complete(s, b);
        }
        require(s.stats().at("generated_tokens") == 12 && s.stats().at("preemptions") == 0
                    && s.stats().at("free_blocks") == 4,
                "exact-fit fixed-length rows must drain without retraction");
    }
    for (const size_t chunk : {0, 8}) {
        Scheduler s(64, 1, 8, 2, false, "fcfs", chunk);
        SchedulerTestPeer::start(s, 3);
        submit(s, "waiting", 1);
        const auto b = SchedulerTestPeer::next(s);
        require(b.num_decode_requests == 3 && b.input_token_count == 3 && !b.has_prefill(),
                "decode must not be capped, nor may prefill enter on an exhausted budget");
    }
    {
        Scheduler s(64, 1, 8, 4, false, "fcfs", 8);
        SchedulerTestPeer::start(s, 2);
        submit(s, "long", 12);
        const auto b = SchedulerTestPeer::next(s);
        require(b.num_decode_requests == 2 && b.has_prefill() && b.ends.back() == 2 && b.input_token_count == 4,
                "mixed chunked prefill must use only the budget left by decode");
    }
    for (const size_t decoding : {0, 2}) {
        Scheduler s(64, 1, 8, 4, false, "fcfs", 0);
        SchedulerTestPeer::start(s, decoding);
        submit(s, "long", 12);
        submit(s, "next", 1);
        const auto b = SchedulerTestPeer::next(s);
        require(b.num_decode_requests == decoding && b.requests.size() == decoding + 1 && b.ends.back() == 12 && b.input_token_count == decoding + 12,
                "first unchunked prefill must run whole even in a mixed batch");
        SchedulerTestPeer::complete(s, b);
        require(SchedulerTestPeer::next(s).requests.back()->request_id == "next",
                "oversized prefill must not lose the next request");
    }
    for (const size_t length : {3, 4}) {
        Scheduler s(64, 1, 8, 4, true, "fcfs", 0);
        SchedulerTestPeer::start(s, 0);
        submit(s, "first", 1);
        submit(s, "second", length);
        const auto b = SchedulerTestPeer::next(s);
        require(b.requests.size() == 1 && b.input_token_count == 1,
                "later unchunked prefill meeting or exceeding the remainder must wait");
        SchedulerTestPeer::complete(s, b);
        const auto next = SchedulerTestPeer::next(s);
        require(next.requests.size() == 1 && next.ends.front() == length,
                "deferred unchunked request must run whole on the next step");
    }
}
