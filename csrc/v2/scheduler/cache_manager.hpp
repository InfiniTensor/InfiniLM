#pragma once
#include "block_allocator.hpp"
#include "request_state.hpp"
#include "state_groups.hpp"
#include <algorithm>
#include <map>
#include <stdexcept>
#include <string>
namespace infinilm::v2 {
// One radix edge is a full KV page. A published node owns one allocator reference.
class CacheManager {
    using Page = std::vector<std::int64_t>;
    struct Node {
        std::map<Page, Node> children;
        std::int32_t block{-1};
        std::uint64_t accessed{};
    };
    BlockAllocator pool_;
    StatePools states_;
    const std::size_t page_;
    const bool enabled_;
    std::map<std::string, Node> roots_;
    std::uint64_t tick_{};
    static Page key(const RequestState &r, std::size_t start, std::size_t width) {
        const auto prompt_len = r.prompt_token_ids.size();
        if (start + width <= prompt_len) {
            auto begin = r.prompt_token_ids.begin() + start;
            return {begin, begin + width};
        }
        if (start >= prompt_len) {
            auto begin = r.generated_token_ids.begin() + (start - prompt_len);
            return {begin, begin + width};
        }
        // One page can straddle the last prompt token and the first reply token.
        Page page;
        page.reserve(width);
        page.insert(page.end(), r.prompt_token_ids.begin() + start, r.prompt_token_ids.end());
        page.insert(page.end(), r.generated_token_ids.begin(), r.generated_token_ids.begin() + (width - (prompt_len - start)));
        return page;
    }
    bool evict_one() {
        Node *parent = nullptr;
        const Page *victim = nullptr;
        std::uint64_t oldest = UINT64_MAX;
        auto visit = [&](auto &self, Node &n) -> void {
            for (auto &[k, child] : n.children) {
                if (!child.children.empty()) {
                    self(self, child);
                } else if (pool_.refcount(child.block) == 1 && child.accessed < oldest) {
                    oldest = child.accessed;
                    parent = &n;
                    victim = &k;
                }
            }
        };
        for (auto &[salt, root] : roots_) {
            visit(visit, root);
        }
        if (!parent) {
            return false;
        }
        auto it = parent->children.find(*victim);
        pool_.release(it->second.block);
        parent->children.erase(it);
        return true;
    }

public:
    CacheManager(std::size_t blocks, std::size_t page, bool enabled, const std::vector<StateGroup> &groups = {})
        : pool_(blocks), states_(groups), page_(page), enabled_(enabled) {
        if (enabled && !states_.empty()) {
            throw std::invalid_argument("hybrid state requires prefix caching disabled until all groups support restore");
        }
    }
    const StatePools &states() const { return states_; }
    bool supports_lookahead() const { return states_.empty(); }
    std::size_t free_count() const { return pool_.free_count(); }
    bool prefix_enabled() const { return enabled_; }
    void resize_unused_pool(std::size_t blocks) {
        if (pool_.capacity() != pool_.free_count() || !roots_.empty()) {
            throw std::logic_error("cannot resize an active KV pool");
        }
        pool_ = BlockAllocator(blocks);
    }
    std::size_t match(const RequestState &r, std::vector<int32_t> *blocks = nullptr) const {
        auto root = roots_.find(r.cache_salt);
        if (!enabled_ || root == roots_.end()) {
            return 0;
        }
        const Node *n = &root->second;
        std::size_t pos = 0;
        for (; pos + page_ < r.prompt_token_ids.size(); pos += page_) {
            auto it = n->children.find(key(r, pos, page_));
            if (it == n->children.end()) {
                break;
            }
            n = &it->second;
            if (blocks) {
                blocks->push_back(n->block);
            }
        }
        return pos;
    }
    void attach_prefix(RequestState &r) {
        auto matched = match(r, &r.block_table);
        for (auto id : r.block_table) {
            pool_.retain(id);
        }
        r.num_computed_tokens = r.num_committed_tokens = matched;
    }
    bool extend(RequestState &r, std::size_t end) {
        const auto pages = end == 0 ? 0 : (end - 1) / page_ + 1;
        if (!pages || pages < r.block_table.size()) {
            throw std::logic_error("invalid KV extension");
        }
        const auto need = pages - r.block_table.size();
        if (!states_.empty()) {
            return states_.extend(pool_, need, r, end);
        }
        while (pool_.free_count() < need && evict_one()) {}
        return pool_.allocate(need, r.block_table);
    }
    void publish(const RequestState &r) {
        if (!enabled_ || r.num_committed_tokens < page_) {
            return;
        }
        auto *n = &roots_[r.cache_salt];
        const auto limit = r.num_committed_tokens;
        for (std::size_t pos = 0; pos + page_ <= limit; pos += page_) {
            auto [it, inserted] = n->children.try_emplace(key(r, pos, page_));
            n = &it->second;
            if (inserted) {
                n->block = r.block_table[pos / page_];
                pool_.retain(n->block);
            }
            n->accessed = ++tick_;
        }
    }
    void release(RequestState &r) {
        states_.release(r);
        pool_.release_all(r.block_table);
        ++r.kv_epoch;
    }
};
} // namespace infinilm::v2
