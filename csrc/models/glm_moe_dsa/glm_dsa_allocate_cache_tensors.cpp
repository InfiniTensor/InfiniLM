#include "glm_dsa_allocate_cache_tensors.hpp"

#include "../../backends/attention_backends.hpp"
#include "../../cache/cache.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <vector>

namespace infinilm::models::glm_moe_dsa {

namespace {
bool layer_uses_indexer_cache_(const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
                               size_t layer_idx) {
    const auto &config_json = model_config->get_config_json();
    const auto indexer_types = config_json.value("indexer_types", nlohmann::json::array());
    if (layer_idx < indexer_types.size()) {
        return indexer_types.at(layer_idx).get<std::string>() != "shared";
    }
    return true;
}

infinilm::runtime::Tensor zeroed_cache_(infinilm::runtime::Runtime &runtime,
                                        const infinilm::runtime::Shape &shape,
                                        infinilm::runtime::DataType dtype) {
    auto tensor = infinilm::runtime::Tensor::empty(runtime, shape, dtype);
    std::vector<std::uint8_t> zeros(tensor->nbytes(), 0);
    if (!zeros.empty()) {
        runtime.memcpyH2D(tensor->data(), zeros.data(), zeros.size(), false);
        runtime.syncStream();
    }
    return tensor;
}
} // namespace

bool glm_config_uses_dsa(const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!model_config) {
        return false;
    }
    return model_config->get_config_json().contains("index_topk");
}

std::vector<size_t> glm_pipeline_layer_boundaries(
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config,
    int pp_size) {
    const size_t num_layers = model_config->get<size_t>("num_hidden_layers");
    if (pp_size < 1 || static_cast<size_t>(pp_size) > num_layers) {
        throw std::runtime_error(
            "GLM pipeline parallel size must be within the model layer count");
    }
    const auto &config_json = model_config->get_config_json();
    const auto indexer_types = config_json.value(
        "indexer_types", nlohmann::json::array());
    std::vector<size_t> boundaries(static_cast<size_t>(pp_size) + 1, 0);
    boundaries.back() = num_layers;
    for (int stage = 1; stage < pp_size; ++stage) {
        const size_t ideal = num_layers * static_cast<size_t>(stage)
                           / static_cast<size_t>(pp_size);
        const size_t min_layer = boundaries[static_cast<size_t>(stage) - 1] + 1;
        const size_t max_layer = num_layers
                               - static_cast<size_t>(pp_size - stage);
        const bool balance_last_stage = stage == pp_size - 1
                                     && std::getenv("INFINILM_EXPERIMENTAL_GLM_BALANCE_LAST_PP_STAGE") != nullptr;
        size_t best = ideal;
        size_t best_distance = std::numeric_limits<size_t>::max();
        for (size_t layer = min_layer; layer <= max_layer; ++layer) {
            const bool fresh_indexer = layer >= indexer_types.size()
                                    || indexer_types.at(layer).get<std::string>() != "shared";
            const size_t distance = layer > ideal ? layer - ideal : ideal - layer;
            if (fresh_indexer
                && (distance < best_distance
                    || (balance_last_stage && distance == best_distance && layer > best))) {
                best = layer;
                best_distance = distance;
            }
        }
        if (best_distance == std::numeric_limits<size_t>::max()) {
            best = std::max(min_layer, std::min(ideal, max_layer));
        }
        boundaries[static_cast<size_t>(stage)] = best;
    }
    return boundaries;
}

GlmDsaCacheTensors glm_dsa_allocate_cache_tensors(
    infinilm::runtime::Runtime &runtime,
    const engine::distributed::RankInfo &rank,
    const cache::CacheConfig *cache_config,
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (cache_config == nullptr) {
        return {};
    }
    if (model_config == nullptr) {
        throw std::runtime_error("glm_dsa_allocate_cache_tensors: model config is null");
    }
    const auto *paged_config = dynamic_cast<const cache::PagedKVCacheConfig *>(cache_config);
    if (paged_config == nullptr) {
        throw std::runtime_error("glm_dsa_allocate_cache_tensors: expected paged cache config");
    }
    if (paged_config->block_size() != 64) {
        throw std::runtime_error("GLM DSA requires block_size=64");
    }

    const size_t num_layers = model_config->get<size_t>("num_hidden_layers");
    const auto boundaries = glm_pipeline_layer_boundaries(model_config, rank.pp_size);
    const size_t local_layer_begin = boundaries[static_cast<size_t>(rank.pp_stage)];
    const size_t local_layer_end = boundaries[static_cast<size_t>(rank.pp_stage) + 1];
    const size_t kv_lora_rank = model_config->get<size_t>("kv_lora_rank");
    const size_t rope_dim = model_config->get<size_t>("qk_rope_head_dim");
    const size_t index_head_dim = model_config->get<size_t>("index_head_dim");
    const size_t mla_stride = kv_lora_rank + 4 * sizeof(float) + rope_dim * sizeof(uint16_t);
    const size_t indexer_stride = index_head_dim + sizeof(float);
    const size_t vendor_stride = kv_lora_rank + rope_dim;
    const bool use_vendor = std::getenv("INFINILM_GLM_FP8_SPARSE_VENDOR") != nullptr;
    const bool use_bf16_indexer = std::getenv("INFINILM_GLM_BF16_INDEXER_VENDOR") != nullptr;
    const size_t num_blocks = paged_config->num_blocks();
    const size_t block_size = paged_config->block_size();

    GlmDsaCacheTensors caches;
    caches.mla_fp8.reserve(num_layers);
    if (use_vendor) {
        caches.mla_vendor.reserve(num_layers);
    }
    caches.indexer.reserve(num_layers);
    for (size_t layer = 0; layer < num_layers; ++layer) {
        const bool local_layer = layer >= local_layer_begin && layer < local_layer_end;
        if (local_layer) {
            caches.mla_fp8.push_back(zeroed_cache_(
                runtime, {num_blocks, block_size, mla_stride}, infinilm::runtime::DataType::kUInt8));
            if (use_vendor) {
                caches.mla_vendor.push_back(zeroed_cache_(
                    runtime, {num_blocks, block_size, vendor_stride}, infinilm::runtime::DataType::kBFloat16));
            }
        } else {
            caches.mla_fp8.emplace_back();
            if (use_vendor) {
                caches.mla_vendor.emplace_back();
            }
        }
        if (local_layer && layer_uses_indexer_cache_(model_config, layer)) {
            caches.indexer.push_back(zeroed_cache_(
                runtime,
                {num_blocks, block_size, use_bf16_indexer ? index_head_dim : indexer_stride},
                use_bf16_indexer ? infinilm::runtime::DataType::kBFloat16
                                 : infinilm::runtime::DataType::kUInt8));
        } else {
            caches.indexer.emplace_back();
        }
    }
    if (rank.tp_rank == 0) {
        size_t indexer_layers = 0;
        for (size_t layer = local_layer_begin; layer < local_layer_end; ++layer) {
            indexer_layers += layer_uses_indexer_cache_(model_config, layer) ? 1 : 0;
        }
        spdlog::info(
            "GLM DSA paged cache: blocks={}, block_size={}, mla_stride={}B, indexer_stride={}B, "
            "pp_stage={}, layers=[{}, {}), local_layers={}, indexer_layers={}, vendor_shadow={}",
            num_blocks, block_size, mla_stride, indexer_stride,
            rank.pp_stage, local_layer_begin, local_layer_end,
            local_layer_end - local_layer_begin, indexer_layers, use_vendor ? "enabled" : "disabled");
    }
    runtime.syncStream();
    return caches;
}

} // namespace infinilm::models::glm_moe_dsa
