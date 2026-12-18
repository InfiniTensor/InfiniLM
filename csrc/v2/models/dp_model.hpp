#pragma once

#include "models/model_factory.hpp"

namespace infinilm::v2 {

std::shared_ptr<InfinilmModel> create_dp_model(
    const std::shared_ptr<config::ModelConfig> &cfg, runtime::Runtime &rt,
    const ::infinilm::engine::distributed::RankInfo &rank, backends::AttentionBackend backend,
    const layers::moe::EPConfig &ep, const cache::CacheConfig *cache, global_state::ForwardContext &ctx);

} // namespace infinilm::v2
