#pragma once

#include <arpa/inet.h>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <limits>
#include <poll.h>
#include <stdexcept>
#include <sys/eventfd.h>
#include <sys/socket.h>
#include <system_error>
#include <unistd.h>
#include <utility>
#include <vector>

namespace infinilm::v2 {

struct GlobalStep {
    bool stop = false;
    bool has_prefill = false;
    size_t total_tokens = 0;
    std::vector<size_t> replica_tokens;
};

// One participant per node. The launcher owns the connected, ordered sockets
// and sets their I/O deadlines. Rank zero has one socket per peer, ordered
// by node rank; every other participant has a single socket to rank zero.
// No request metadata, device handles or KV indices cross this interface.
class StepCoordinator {
public:
    StepCoordinator(size_t nodes, size_t node, size_t local_groups, std::vector<int> peers)
        : nodes_(nodes), node_(node), groups_(local_groups), peers_(std::move(peers)) {
        if (nodes < 2 || node >= nodes || !local_groups || nodes > std::numeric_limits<uint32_t>::max() / local_groups || peers_.size() != (node ? 1 : nodes - 1)) {
            throw std::invalid_argument("invalid DP coordinator topology");
        }
        rows_.resize(nodes_ * (header + groups_));
        wake_ = eventfd(0, EFD_CLOEXEC | EFD_NONBLOCK);
        if (wake_ < 0) {
            throw std::system_error(errno, std::generic_category(), "DP eventfd");
        }
    }

    ~StepCoordinator() { ::close(wake_); }

    // A submission racing with the empty vote must start another wave. A
    // stale notification can at most cause one extra empty vote, not a GPU step.
    void notify() const noexcept {
        while (eventfd_write(wake_, 1) < 0 && errno == EINTR) {}
    }

    // Wake a parked wave without tearing down the collective in flight.
    // A real I/O failure still interrupts the other peers immediately.
    void request_stop() noexcept {
        stop_requested_ = true;
        notify();
    }
    bool stopped() const noexcept { return stopped_; }

    // Zero is quiescent. Include idle owners: they also execute EP work.
    uint64_t active_step() const noexcept { return active_step_.load(); }

    void interrupt() const noexcept {
        for (auto fd : peers_) {
            ::shutdown(fd, SHUT_RDWR);
        }
        notify();
    }

    // Park only after unanimous quiescence. Each link exchanges one wake
    // word in each direction, including simultaneous and remote-only arrivals.
    void park() {
        std::vector<pollfd> fds{{wake_, POLLIN, 0}};
        for (auto fd : peers_) {
            fds.push_back({fd, POLLIN, 0});
        }
        while (::poll(fds.data(), fds.size(), -1) < 0) {
            if (errno != EINTR) {
                throw std::system_error(errno, std::generic_category(), "DP wake poll");
            }
        }
        if (fds.front().revents & POLLIN) {
            eventfd_t value;
            while (eventfd_read(wake_, &value) < 0 && errno == EINTR) {}
        }
        uint32_t wake = htonl(0x44505731);
        for (auto fd : peers_) {
            transfer(fd, &wake, 1, true);
        }
        for (auto fd : peers_) {
            uint32_t received;
            transfer(fd, &received, 1, false);
            if (received != wake) {
                throw std::runtime_error("DP wake protocol mismatch");
            }
        }
    }

    StepCoordinator(const StepCoordinator &) = delete;
    StepCoordinator &operator=(const StepCoordinator &) = delete;

    // Even a locally empty scheduler votes. Only a globally empty plan can
    // park. Validate the complete matrix before releasing any rank for EP.
    GlobalStep agree(const std::vector<size_t> &tokens, bool has_prefill) {
        if (failed_) {
            throw std::logic_error("DP session already failed");
        }
        try {
            if (tokens.size() != groups_) {
                throw std::invalid_argument("incorrect number of local DP groups");
            }
            auto *local = row(node_);
            local[0] = htonl(static_cast<uint32_t>(step_ >> 32));
            local[1] = htonl(static_cast<uint32_t>(step_));
            local[2] = htonl(node_);
            local[3] = htonl((has_prefill ? 1u : 0u) | (stop_requested_ ? 2u : 0u));
            for (size_t i = 0; i < groups_; ++i) {
                if (tokens[i] > std::numeric_limits<int32_t>::max()) {
                    throw std::overflow_error("DP token count exceeds int32");
                }
                local[header + i] = htonl(tokens[i]);
            }
            if (!node_) {
                for (size_t i = 1; i < nodes_; ++i) {
                    transfer(peers_[i - 1], row(i), header + groups_, false);
                }
            } else {
                transfer(peers_.front(), local, header + groups_, true);
                transfer(peers_.front(), rows_.data(), rows_.size(), false);
            }
            auto plan = validate();
            if (!node_) {
                for (auto fd : peers_) {
                    transfer(fd, rows_.data(), rows_.size(), true);
                }
            }
            stopped_ = plan.stop;
            ++step_;
            active_step_ = plan.stop || !plan.total_tokens ? 0 : step_;
            return plan;
        } catch (...) {
            failed_ = true;
            for (auto fd : peers_) {
                ::shutdown(fd, SHUT_RDWR);
            }
            throw;
        }
    }

private:
    static constexpr size_t header = 4;
    size_t nodes_, node_, groups_;
    std::vector<int> peers_;
    std::vector<uint32_t> rows_;
    std::atomic<uint64_t> active_step_{0};
    uint64_t step_ = 0;
    std::atomic<bool> stop_requested_{false}, stopped_{false};
    bool failed_ = false;
    int wake_ = -1;

    uint32_t *row(size_t i) { return rows_.data() + i * (header + groups_); }

    GlobalStep validate() {
        GlobalStep plan;
        plan.replica_tokens.reserve(nodes_ * groups_);
        for (size_t i = 0; i < nodes_; ++i) {
            const auto *p = row(i);
            const uint64_t step = (uint64_t(ntohl(p[0])) << 32) | ntohl(p[1]);
            if (step != step_ || ntohl(p[2]) != i || ntohl(p[3]) > 3) {
                throw std::runtime_error("inconsistent DP step or node rank");
            }
            const size_t before = plan.total_tokens;
            for (size_t j = 0; j < groups_; ++j) {
                const auto count = ntohl(p[header + j]);
                if (count > std::numeric_limits<int32_t>::max() - plan.total_tokens) {
                    throw std::overflow_error("packed DP tokens exceed int32");
                }
                plan.replica_tokens.push_back(count);
                plan.total_tokens += count;
            }
            plan.stop |= (ntohl(p[3]) & 2u) != 0;
            if (ntohl(p[3]) & 1u) {
                if (before == plan.total_tokens) {
                    throw std::runtime_error("empty DP node reported prefill");
                }
                plan.has_prefill = true;
            }
        }
        return plan;
    }

    static void transfer(int fd, uint32_t *words, size_t count, bool sending) {
        auto *bytes = reinterpret_cast<char *>(words);
        size_t left = count * sizeof(uint32_t);
        while (left) {
            auto n = sending ? ::send(fd, bytes, left, MSG_NOSIGNAL) : ::recv(fd, bytes, left, 0);
            if (n < 0 && errno == EINTR) {
                continue;
            }
            if (n < 0) {
                throw std::system_error(errno, std::generic_category(), "DP step exchange");
            }
            if (!n) {
                throw std::runtime_error("DP peer disconnected");
            }
            bytes += n;
            left -= n;
        }
    }
};

} // namespace infinilm::v2
