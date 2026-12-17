#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../config/model_config.hpp"
#include "base_cache.hpp"
#include "runtime/tensor.hpp"

#include <utility>

namespace infinilm::cache {
struct DeepseekV4CompressState {
    runtime::Tensor kv, score, ape;
    runtime::Tensor saved_kv, saved_score;
    bool checkpointed{false};
    std::vector<std::pair<runtime::Tensor, runtime::Tensor>> checkpoint_inputs;
};
struct DeepseekV4LayerState {
    static constexpr size_t raw_page_size = 256;
    size_t compressed_page_size{0};
    runtime::Tensor raw_kv, compressed_kv, ring_slots, raw_pages, compressed_pages;
    size_t raw_page_offset{0}, compressed_page_offset{0};
    DeepseekV4CompressState compressor, index_compressor;
    runtime::Tensor index_keys, index_scales, index_row_ends;
};
struct DeepseekV4LayerPages {
    size_t compressed_page_size{0};
    runtime::Tensor raw, compressed;
    runtime::Tensor index_keys, index_scales;
    runtime::Tensor pool_kv, pool_score, index_pool_kv, index_pool_score;
};
struct DeepseekV4CacheStorage {
    DeepseekV4CacheStorage(runtime::Runtime &runtime, const config::ModelConfig &config, size_t capacity, size_t rows);
    size_t capacity, rows, window, raw_capacity;
    runtime::Tensor positions, ring_slots, pool, index_row_ends;
    std::vector<size_t> ratios, free_slots;
    std::vector<DeepseekV4LayerPages> layers;
    DeepseekV4LayerPages mtp;
};
struct DeepseekV4Cache {
    explicit DeepseekV4Cache(std::shared_ptr<DeepseekV4CacheStorage> storage);
    ~DeepseekV4Cache();
    DeepseekV4Cache(const DeepseekV4Cache &) = delete;
    DeepseekV4Cache &operator=(const DeepseekV4Cache &) = delete;
    // One draft and a guaranteed anchor. Only an overlap ending on
    // the speculative token can require a history rollback.
    static void save_overlap(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states);
    static void restore_overlap(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states,
                                const int64_t *accepted, size_t stride);
    static void save(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states, size_t verify_tokens);
    static void restore(runtime::Runtime &runtime, const std::vector<DeepseekV4Cache *> &states,
                        const runtime::Tensor &accepted);
    std::shared_ptr<DeepseekV4CacheStorage> storage;
    size_t slot, capacity, next_position{0}, mtp_next_position{0};
    runtime::Tensor positions;
    std::vector<DeepseekV4LayerState> layers;
    DeepseekV4LayerState mtp;
    runtime::Tensor next_token, draft_token, draft_hidden;

private:
    void prepare_save(runtime::Runtime &runtime);
    std::vector<std::pair<runtime::Tensor, runtime::Tensor>> pool_snapshots_;
    runtime::Tensor pool_state_;
    size_t saved_position_{0}, saved_mtp_position_{0};
};

class DeepseekV4CacheBatch final : public Cache {
public:
    explicit DeepseekV4CacheBatch(size_t num_rows) : rows(num_rows) {}
    std::shared_ptr<DeepseekV4CacheStorage> storage;
    std::vector<std::shared_ptr<DeepseekV4Cache>> rows;
};
} // namespace infinilm::cache
#endif
