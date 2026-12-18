#pragma once
#include "rank_group.hpp"
#include <array>
#include <atomic>
#include <limits>
#include <stdexcept>

namespace infinilm::v2::engine {

// Two slots cover one running step and one lookahead. The producer alone
// advances sequence_; the consumer releases a slot only after copying IDs.
template <class Slot>
class ExecutionRing {
public:
    template <class Launch>
    ExecutionHandle submit(const StepPlan &plan, Launch launch) {
        if (plan.source_rows.empty() != (plan.previous.sequence == 0)
            || (!plan.source_rows.empty() && (!plan.asynchronous || !previous_async_ || plan.previous.sequence != sequence_))) {
            throw std::logic_error("invalid previous V2 execution handle");
        }
        ExecutionHandle handle{sequence_ + 1};
        auto &entry = entries_[sequence_ % entries_.size()];
        if (entry.state.load(std::memory_order_acquire) != 0) {
            throw std::logic_error("V2 execution slot still in use");
        }
        const bool async = plan.asynchronous;
        launch(entry.slot);
        previous_async_ = async;
        sequence_ = handle.sequence;
        entry.state.store(sequence_, std::memory_order_release);
        return handle;
    }

    template <class Read>
    auto collect(ExecutionHandle handle, Read read) {
        auto expected = handle.sequence;
        auto &entry = entries_[(expected - 1) % entries_.size()];
        constexpr auto reading = std::numeric_limits<std::uint64_t>::max();
        if (!expected || expected == reading || !entry.state.compare_exchange_strong(expected, reading)) {
            throw std::logic_error("invalid or already collected V2 execution handle");
        }
        // A failed wait poisons this slot: it must not be reused for DMA.
        auto result = read(entry.slot);
        entry.state.store(0, std::memory_order_release);
        return result;
    }

private:
    struct Entry {
        std::atomic<std::uint64_t> state{0};
        Slot slot{};
    };
    std::array<Entry, 2> entries_;
    std::uint64_t sequence_{};
    bool previous_async_{};
};

} // namespace infinilm::v2::engine
