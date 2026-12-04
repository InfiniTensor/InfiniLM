#pragma once
#include "cache_manager.hpp"
#include <deque>
#include <memory>
#include <stdexcept>
namespace infinilm::v2 {
class SchedulePolicy {
    enum class Priority { FirstCome,
                          LongestPrefix };
    Priority policy_;

public:
    explicit SchedulePolicy(const std::string &name) : policy_(name == "lpm" ? Priority::LongestPrefix : Priority::FirstCome) {
        if (name != "fcfs" && name != "lpm") {
            throw std::invalid_argument("unknown V2 schedule policy: " + name);
        }
    }
    auto next(std::deque<std::shared_ptr<RequestState>> &waiting, const CacheManager &cache) const {
        auto it = waiting.begin();
        if (policy_ == Priority::LongestPrefix && (*it)->block_table.empty()) {
            std::size_t best = 0;
            for (auto candidate = it; candidate != waiting.end(); ++candidate) {
                auto hit = cache.match(**candidate);
                if (hit > best) {
                    best = hit;
                    it = candidate;
                }
            }
        }
        return it;
    }
};
} // namespace infinilm::v2
