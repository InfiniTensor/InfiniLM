#include "glm_dsa_allocate_cache_tensors.hpp"

#include "../../backends/attention_backends.hpp"
#include "../../cache/cache.hpp"
#include "../../utils.hpp"
#include "runtime/runtime.hpp"

#include <nlohmann/json.hpp>
#include <spdlog/spdlog.h>

#include <cstdlib>
#include <cstdint>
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
    const size_t kv_lora_rank = model_config->get<size_t>("kv_lora_rank");
    const size_t rope_dim = model_config->get<size_t>("qk_rope_head_dim");
    const size_t index_head_dim = model_config->get<size_t>("index_head_dim");
    const size_t mla_stride = kv_lora_rank + 4 * sizeof(float) + rope_dim * sizeof(uint16_t);
    const size_t indexer_stride = index_head_dim + sizeof(float);
    const size_t vendor_stride = kv_lora_rank + rope_dim;
    const bool use_vendor = std::getenv("INFINILM_GLM_FP8_SPARSE_VENDOR") != nullptr;
    const size_t num_blocks = paged_config->num_blocks();
    const size_t block_size = paged_config->block_size();

    GlmDsaCacheTensors caches;
    caches.mla_fp8.reserve(num_layers);
    if (use_vendor) {
        caches.mla_vendor.reserve(num_layers);
    }
    caches.indexer.reserve(num_layers);
    for (size_t layer = 0; layer < num_layers; ++layer) {
        caches.mla_fp8.push_back(zeroed_cache_(
            runtime, {num_blocks, block_size, mla_stride}, infinilm::runtime::DataType::kUInt8));
        if (use_vendor) {
            caches.mla_vendor.push_back(zeroed_cache_(
                runtime, {num_blocks, block_size, vendor_stride}, infinilm::runtime::DataType::kBFloat16));
        }
        if (layer_uses_indexer_cache_(model_config, layer)) {
            caches.indexer.push_back(zeroed_cache_(
                runtime, {num_blocks, block_size, indexer_stride}, infinilm::runtime::DataType::kUInt8));
        } else {
            caches.indexer.emplace_back();
        }
    }
    if (rank.tp_rank == 0) {
        size_t indexer_layers = 0;
        for (size_t layer = 0; layer < num_layers; ++layer) {
            indexer_layers += layer_uses_indexer_cache_(model_config, layer) ? 1 : 0;
        }
        spdlog::info(
            "GLM DSA paged cache: blocks={}, block_size={}, mla_stride={}B, indexer_stride={}B, "
            "layers={}, indexer_layers={}, vendor_shadow={}",
            num_blocks, block_size, mla_stride, indexer_stride,
            num_layers, indexer_layers, use_vendor ? "enabled" : "disabled");
    }
    runtime.syncStream();
    return caches;
}

} // namespace infinilm::models::glm_moe_dsa
