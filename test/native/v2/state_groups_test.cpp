#include "v2/scheduler/scheduler.hpp"
#include <stdexcept>

using namespace infinilm::v2;
namespace infinilm::v2 {
struct SchedulerTestPeer {
    static void start(Scheduler &s) { s.scheduler_started_ = true; }
    static ScheduleBatch next(Scheduler &s) { return s.get_next_batch_to_run(); }
    static void complete(Scheduler &s, const ScheduleBatch &b) {
        std::vector<int64_t> tokens(b.requests.size(), 7);
        s.process_batch_result(b, tokens.data(), {}, {}, {});
    }
    static const CacheManager &cache(const Scheduler &s) { return s.cache_; }
};
} // namespace infinilm::v2

static void check(bool ok, const char *msg) {
    if (!ok) {
        throw std::runtime_error(msg);
    }
}

static void submit(Scheduler &s, const char *id, size_t length, size_t output) {
    s.submit(id, std::vector<int64_t>(length, 1), output, {}, true, 0, 1, 1);
}

int main() {
    using K = StateGroup::Kind;
    {
        // Two slots, but only four primary pages. The paired pool by itself
        // would admit both a full-length request and another prompt.
        Scheduler s(4, 4, 2, 8, false, "fcfs", 4, {{K::RequestSlot, 2}, {K::CompletedGroups, 4, 4, 2}});
        SchedulerTestPeer::start(s);
        auto submit_eos = [&](const char *id, size_t input, size_t output) {
            s.submit(id, std::vector<int64_t>(input, 1), output, {7}, false, 0, 1, 1);
        };
        submit_eos("long", 10, 6);
        submit_eos("small-a", 2, 2);
        submit_eos("small-b", 3, 2);
        for (const size_t end : {4, 8, 10}) {
            auto b = SchedulerTestPeer::next(s);
            check(b.requests.size() == 1 && b.ends.front() == end, "reserve the full horizon before admitting another row");
            check(SchedulerTestPeer::cache(s).free_count() == 4 - (end + 3) / 4, "do not physically preallocate");
            SchedulerTestPeer::complete(s, b);
        }
        auto both = SchedulerTestPeer::next(s);
        check(both.requests.size() == 2, "early EOS releases the unused reservation for concurrent short rows");
        SchedulerTestPeer::complete(s, both);
        check(s.stats().at("preemptions") == 0 && s.stats().at("free_blocks") == 4, "no retraction or leak");

        s.submit("decode", {1, 2}, 13, {}, false, 0, 1, 1);
        SchedulerTestPeer::complete(s, SchedulerTestPeer::next(s));
        submit_eos("wait", 5, 2);
        auto decode = SchedulerTestPeer::next(s);
        check(decode.num_decode_requests == 1 && decode.requests.size() == 1, "protect an EOS-enabled decode row from a new prefill");
        SchedulerTestPeer::complete(s, decode);
        check(s.abort("decode"), "cancel active row");
        auto after = SchedulerTestPeer::next(s);
        check(after.requests.size() == 1 && after.requests.front()->request_id == "wait", "cancel releases the reservation");
    }
    const std::vector<StateGroup> plan{{K::RequestSlot, 2}, {K::CompletedGroups, 3, 2, 2}};
    CacheManager pool(5, 2, false, plan);
    check(!pool.supports_lookahead(), "no writes past commit on mutable state");
    check(pool.states().fits(13) && !pool.states().fits(14), "complete groups only");
    RequestState a, b;
    a.prompt_token_ids.resize(7);
    a.max_new_tokens = 3; // 9 computed rows including 2 decode inputs
    b.prompt_token_ids.resize(6);
    b.max_new_tokens = 3;
    check(pool.extend(a, 1), "first partial pair");
    const auto slot = a.state_tables.at(0);
    check(slot.size() == 1 && a.state_tables.at(1).empty(), "no partial group visible");
    check(!pool.extend(b, 1), "logical promises exclude a later overcommit");
    check(pool.free_count() == 4 && b.block_table.empty() && b.state_tables.empty()
              && pool.states().available(0) == 1 && pool.states().available(1) == 3,
          "failed secondary admission changes nothing");
    check(pool.extend(a, 2) && a.state_tables[1].size() == 1, "pair completion");
    check(pool.extend(a, 5) && a.state_tables[1].size() == 1, "partial next page");
    check(pool.extend(a, 9) && a.state_tables[1].size() == 2 && a.state_tables[0] == slot, "stable lease");
    b.max_new_tokens = 1;
    check(!pool.extend(b, 1) && b.state_tables.empty(), "primary OOM must not take a slot");
    pool.release(a);
    check(pool.free_count() == 5 && pool.states().available(0) == 2 && pool.states().available(1) == 3, "all groups freed");
    check(pool.extend(b, 6), "reuse after release");
    pool.release(b);
    bool rejected = false;
    try {
        CacheManager invalid(5, 2, true, plan);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "dense radix alone cannot resume hybrid state");
    Scheduler s(16, 2, 4, 32, false, "fcfs", 3, {{K::RequestSlot, 1}, {K::CompletedGroups, 2, 2, 2}});
    SchedulerTestPeer::start(s);
    rejected = false;
    try {
        submit(s, "oversize", 10, 1);
    } catch (const std::invalid_argument &) {
        rejected = true;
    }
    check(rejected, "reject an impossible state reservation before enqueue");
    submit(s, "a", 5, 4);
    submit(s, "b", 5, 4);
    auto first = SchedulerTestPeer::next(s);
    check(first.requests.size() == 1 && first.ends.at(0) == 3, "partial prefill");
    const auto &state = SchedulerTestPeer::cache(s).states();
    check(s.abort("a") && state.available(0) == 0, "in-flight cancellation must retain the slot");
    SchedulerTestPeer::complete(s, first);
    check(state.available(0) == 1 && state.available(1) == 2, "completion releases aborted state");
    submit(s, "a", 5, 4);
    for (int step = 0; step < 10; ++step) {
        auto batch = SchedulerTestPeer::next(s);
        check(batch.requests.size() == 1 && batch.requests.front()->request_id == (step < 5 ? "b" : "a"), "slot isolation across chunk/decode/reused ID");
        SchedulerTestPeer::complete(s, batch);
    }
    check(state.available(0) == 1 && state.available(1) == 2 && s.stats().at("free_blocks") == 16, "terminal release");
}
