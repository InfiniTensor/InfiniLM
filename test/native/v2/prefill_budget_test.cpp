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

int main() {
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
