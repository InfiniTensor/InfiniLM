#include "v2/scheduler/step_coordinator.hpp"

#include <cassert>
#include <future>
#include <unistd.h>

using namespace infinilm::v2;

namespace {
struct Channel {
    int fd[2];
    Channel() {
        if (socketpair(AF_UNIX, SOCK_STREAM, 0, fd) != 0) {
            throw std::system_error(errno, std::generic_category(), "socketpair");
        }
    }
    ~Channel() {
        close(fd[0]);
        close(fd[1]);
    }
};

template <class F>
void must_fail(F action) {
    try {
        action();
    } catch (const std::exception &) {
        return;
    }
    throw std::runtime_error("expected DP step to fail");
}
} // namespace

int main() {
    Channel a, b;
    StepCoordinator leader(3, 0, 2, {a.fd[0], b.fd[0]});
    StepCoordinator first(3, 1, 2, {a.fd[1]});
    StepCoordinator last(3, 2, 2, {b.fd[1]});
    for (size_t n : {0, 1, 12345}) {
        auto f = std::async(std::launch::async, [&] { return first.agree({n, 0}, n > 1); });
        auto g = std::async(std::launch::async, [&] { return last.agree({0, 0}, false); });
        for (const auto &vote : {leader.agree({0, n}, false), f.get(), g.get()}) {
            assert((last.active_step() != 0) == (n != 0));
            assert(vote.replica_tokens == std::vector<size_t>({0, n, n, 0, 0, 0}));
            assert(vote.total_tokens == 2 * n);
            assert(vote.has_prefill == (n > 1));
        }
    }

    // Notify before park (arrival raced with drain), including simultaneous
    // wakeups. A subsequent vote must not read a leftover wake word.
    for (auto *source : {&first, &leader, &last}) {
        source->notify();
        if (source == &leader) {
            last.notify();
        }
        auto participate = [](StepCoordinator &steps) {
            steps.park();
            return steps.agree({0, 1}, false).total_tokens;
        };
        auto f = std::async(std::launch::async, participate, std::ref(first));
        auto g = std::async(std::launch::async, participate, std::ref(last));
        auto total = participate(leader);
        assert(total == 3 && f.get() == total && g.get() == total);
    }
    // A peer disconnect must also release peers blocked on the plan.
    auto blocked = std::async(std::launch::async, [&] { must_fail([&] { last.agree({1, 0}, false); }); });
    shutdown(a.fd[1], SHUT_RDWR);
    must_fail([&] { leader.agree({0, 1}, false); });
    blocked.get();
    must_fail([&] { leader.agree({0, 1}, false); });

    // A restarted peer may not join an existing session at step zero.
    Channel c;
    StepCoordinator root(2, 0, 1, {c.fd[0]});
    StepCoordinator peer(2, 1, 1, {c.fd[1]});
    auto ok = std::async(std::launch::async, [&] { return peer.agree({1}, false); });
    root.agree({1}, false);
    ok.get();
    StepCoordinator restarted(2, 1, 1, {c.fd[1]});
    auto stale = std::async(std::launch::async, [&] { must_fail([&] { restarted.agree({1}, false); }); });
    must_fail([&] { root.agree({1}, false); });
    stale.get();

    // Graceful shutdown is a vote, not a disconnect. Test both directions
    // with another request queued on the non-stopping side.
    for (bool remote : {true, false}) {
        Channel link;
        StepCoordinator left(2, 0, 1, {link.fd[0]});
        StepCoordinator right(2, 1, 1, {link.fd[1]});
        (remote ? right : left).request_stop();
        auto run = [](StepCoordinator &s) {
            s.park();
            auto plan = s.agree({1}, false);
            assert(plan.stop && s.stopped() && !s.active_step());
        };
        auto worker = std::async(std::launch::async, run, std::ref(right));
        run(left);
        worker.get();
    }

    Channel d;
    StepCoordinator bad(2, 0, 1, {d.fd[0]});
    StepCoordinator idle(2, 1, 1, {d.fd[1]});
    auto invalid = std::async(std::launch::async, [&] { must_fail([&] { idle.agree({0}, true); }); });
    must_fail([&] { bad.agree({1}, false); });
    invalid.get();
}
