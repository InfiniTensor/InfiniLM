#pragma once

#include "block_allocator.hpp"
#include "request_state.hpp"

#include <stdexcept>
#include <vector>

namespace infinilm::v2 {

// One allocation map per distinct lifetime, not per layer. Layers sharing a
// map may still have different backing tensors (e.g. compressed KV and keys).
struct StateGroup {
    enum class Kind { RequestSlot,
                      CompletedGroups };
    Kind kind;
    std::size_t capacity;
    std::size_t page_rows{1};
    std::size_t tokens_per_row{1};

    std::size_t pages(std::size_t end) const {
        if (kind == Kind::RequestSlot) {
            return end != 0;
        }
        // Incomplete groups live in the request slot, never in a shared page.
        const auto rows = end / tokens_per_row;
        return rows == 0 ? 0 : 1 + (rows - 1) / page_rows;
    }
};

// The scheduler lock covers planning through commit. Reserve each request's
// maximum demand logically, but allocate physical pages only as rows mature.
class StatePools {
    struct Pool {
        StateGroup spec;
        BlockAllocator blocks;
        std::size_t promised{};
    };
    std::vector<Pool> pools_;

    static std::size_t horizon(const RequestState &r) {
        return r.prompt_token_ids.size() + r.max_new_tokens - 1;
    }

public:
    explicit StatePools(const std::vector<StateGroup> &groups) {
        for (auto spec : groups) {
            if (!spec.capacity || !spec.tokens_per_row || !spec.page_rows || (spec.kind == StateGroup::Kind::RequestSlot && (spec.tokens_per_row != 1 || spec.page_rows != 1))) {
                throw std::invalid_argument("invalid V2 state group dimensions");
            }
            pools_.push_back({spec, BlockAllocator(spec.capacity)});
        }
    }

    bool empty() const { return pools_.empty(); }
    std::size_t available(std::size_t i) const { return pools_.at(i).blocks.free_count(); }
    bool fits(std::size_t end) const {
        for (const auto &p : pools_) {
            if (p.spec.pages(end) > p.spec.capacity) {
                return false;
            }
        }
        return true;
    }

    // Preflight every pool and all potentially throwing vector growth before
    // taking any IDs. No other request can race allocate() under the lock.
    bool extend(BlockAllocator &primary, std::size_t need, RequestState &r, std::size_t end) {
        if (end > horizon(r)) {
            throw std::logic_error("state allocation exceeds request horizon");
        }
        bool fresh = r.state_tables.empty();
        if (need > primary.free_count()) {
            return false;
        }
        std::vector<std::vector<std::int32_t>> pending;
        if (fresh) {
            for (const auto &p : pools_) {
                if (p.spec.pages(horizon(r)) > p.spec.capacity - p.promised) {
                    return false;
                }
            }
            pending.resize(pools_.size());
        }
        auto &tables = fresh ? pending : r.state_tables;
        for (std::size_t i = 0; i < pools_.size(); ++i) {
            const auto &p = pools_[i];
            auto &table = tables[i];
            const auto pages = p.spec.pages(end);
            if (pages < table.size() || pages - table.size() > p.blocks.free_count()) {
                throw std::logic_error("invalid V2 state group reservation");
            }
            table.reserve(pages);
        }
        if (!primary.allocate(need, r.block_table)) {
            return false;
        }
        if (fresh) {
            r.state_tables = std::move(pending);
        }
        for (std::size_t i = 0; i < pools_.size(); ++i) {
            auto &p = pools_[i];
            auto &table = r.state_tables[i];
            if (!p.blocks.allocate(p.spec.pages(end) - table.size(), table)) {
                throw std::logic_error("lost V2 state reservation");
            }
            if (fresh) {
                p.promised += p.spec.pages(horizon(r));
            }
        }
        return true;
    }

    void release(RequestState &r) {
        for (std::size_t i = 0; i < r.state_tables.size(); ++i) {
            auto &p = pools_[i];
            p.blocks.release_all(r.state_tables[i]);
            p.promised -= p.spec.pages(horizon(r));
        }
        r.state_tables.clear();
    }
};
} // namespace infinilm::v2
