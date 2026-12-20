#pragma once

#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "runtime/runtime.hpp"
#include <cstdlib>
#include <string_view>

namespace infinilm::layers::causal_lm_templates::detail {

inline bool use_qwen3_moe_parallel_io(const config::ModelConfig &config,
                                     const infinilm::runtime::Runtime &,
                                     const engine::distributed::RankInfo &rank) {
    if (rank.tp_size <= 1 || !rank.comm || config.get<std::string>("model_type") != "qwen3_moe") {
        return false;
    }
    const auto *option = std::getenv("INFINILM_QWEN3_MOE_PARALLEL_IO");
    return option ? std::string_view(option) == "1" : config.get_or<bool>("parallel_io", false);
}

inline infinilm::runtime::Tensor gather_last_dimension(
    infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &local,
    size_t ranks, infinicclComm_t comm) {
    const auto columns = local->shape().back();
    const auto rows = local->numel() / columns;
    auto gathered = infinilm::runtime::Tensor::empty(
        runtime, {ranks, rows, columns}, local->dtype());
    engine::distributed::allgather_(
        runtime, gathered, local->view({rows, columns}), comm, true);
    auto shape = local->shape();
    shape.back() *= ranks;
    return gathered->permute({1, 0, 2})->contiguous(runtime)->view(shape);
}

} // namespace infinilm::layers::causal_lm_templates::detail
