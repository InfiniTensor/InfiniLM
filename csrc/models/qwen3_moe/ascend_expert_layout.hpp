#pragma once

#include "../../layers/moe/ep/ep_config.hpp"

#include <stdexcept>
#include <string_view>

namespace infinilm::models::qwen3_moe {

struct AscendExpertLayout {
    layers::moe::ExpertPlacement placement;
    size_t shard_rank;
    size_t shards;
};

// Adjacent ranks own the same experts and disjoint intermediate channels.
// The loader and local routing must use exactly the same expert interval.
inline AscendExpertLayout ascend_expert_layout(layers::moe::EPConfig ep, size_t experts,
                                               size_t intermediate, std::string_view setting) {
    if (setting != "1" && setting != "2" && setting != "4" && setting != "8") {
        throw std::invalid_argument("INFINILM_ASCEND_EXPERT_SHARDS must be 1, 2, 4 or 8");
    }
    const size_t shards = setting.front() - '0';
    if (ep.backend == layers::moe::EPBackend::Disabled || ep.ep_size == 0 || ep.ep_rank >= ep.ep_size
        || ep.ep_size % shards || experts % ep.ep_size || intermediate == 0 || intermediate % shards) {
        throw std::invalid_argument("Invalid Ascend expert sharding geometry");
    }
    const size_t shard_rank = ep.ep_rank % shards;
    ep.ep_size /= shards;
    ep.ep_rank /= shards;
    return {layers::moe::make_expert_placement(ep, experts), shard_rank, shards};
}

} // namespace infinilm::models::qwen3_moe
