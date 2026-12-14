#pragma once

#include "../../cache/cache.hpp"
#include "../../config/model_config.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "runtime/tensor.hpp"

#include <cstddef>
#include <memory>
#include <vector>

namespace infinilm::models::glm_moe_dsa {

// True when the model declares a DSA `index_topk` and therefore uses the
// GLM sparse MLA path instead of the dense latent KV cache.
bool glm_config_uses_dsa(const std::shared_ptr<infinilm::config::ModelConfig> &model_config);

std::vector<size_t> glm_pipeline_layer_boundaries(
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    int pp_size);

// Per-layer cache set used by the GLM DSA path. `mla_vendor` is only filled
// when INFINILM_GLM_FP8_SPARSE_VENDOR requests a bf16 shadow cache.
struct GlmDsaCacheTensors {
    std::vector<infinilm::runtime::Tensor> mla_fp8;
    std::vector<infinilm::runtime::Tensor> mla_vendor;
    std::vector<infinilm::runtime::Tensor> indexer;
};

GlmDsaCacheTensors glm_dsa_allocate_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank,
    const cache::CacheConfig *cache_config,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config);

} // namespace infinilm::models::glm_moe_dsa
