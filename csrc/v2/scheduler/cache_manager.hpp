#pragma once
#include "block_allocator.hpp"
#include "request_state.hpp"
#include <algorithm>
#include <map>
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
    const std::size_t page_;
    const bool enabled_;
    std::map<std::string, Node> roots_;
    std::uint64_t tick_{};
    static Page key(const RequestState &r, std::size_t start, std::size_t width) {
        auto begin = r.prompt_token_ids.begin() + start;
        return {begin, begin + width};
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
    CacheManager(std::size_t blocks, std::size_t page, bool enabled)
        : pool_(blocks), page_(page), enabled_(enabled) {}
    std::size_t free_count() const { return pool_.free_count(); }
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
    bool admit(RequestState &r) {
        std::vector<int32_t> blocks;
        auto matched = match(r, &blocks);
        for (auto b : blocks) {
            pool_.retain(b);
        }
        const auto pages = (r.prompt_token_ids.size() + r.max_new_tokens - 2) / page_ + 1;
        auto need = pages - blocks.size();
        while (pool_.free_count() < need && evict_one()) {}
        if (!pool_.allocate(need, blocks)) {
            pool_.release_all(blocks);
            return false;
        }
        r.block_table.swap(blocks);
        r.num_computed_tokens = r.num_committed_tokens = matched;
        return true;
    }
    void publish(const RequestState &r) {
        if (!enabled_ || r.num_committed_tokens < page_) {
            return;
        }
        auto *n = &roots_[r.cache_salt];
        auto limit = std::min(r.prompt_token_ids.size(), r.num_committed_tokens);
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
    void release(RequestState &r) { pool_.release_all(r.block_table); }
};
} // namespace infinilm::v2
