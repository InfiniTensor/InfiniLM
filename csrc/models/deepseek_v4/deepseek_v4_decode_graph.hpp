#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../cache/deepseek_v4_cache.hpp"
#include "../../execution/graph/graph.hpp"
#include "../infinilm_model.hpp"

#include <array>
#include <map>
#include <tuple>

namespace infinilm::global_state {
struct StaticHostInputs;
}

namespace infinilm::models::deepseek_v4 {
enum class DecodeGraphRole { TargetVerify,
                             Draft,
                             Commit };
using DecodeGraphKey = std::tuple<DecodeGraphRole, size_t, size_t, bool>;

// Each upload owns a distinct host slot until the MTP round's result transfer
// completes. Device destinations can be reused in stream submission order.
struct DecodeStaging {
    void copy_to_device(runtime::Runtime &runtime, runtime::Tensor destination,
                        const std::vector<runtime::Tensor> &sources);
    std::vector<std::shared_ptr<runtime::Memory>> buffers;
    size_t used{0};
};

// Match the S5000's 56 MPs so a full MLA schedule fits in one wave.
inline size_t mla_schedule_parts(runtime::Device::Type type) {
    return type == runtime::Device::Type::kMoore ? 56 : 64;
}

struct DecodeAttentionMetadata {
    runtime::Tensor raw, extra, lengths, extra_lengths, write_slots, metadata, splits;
};
struct DecodeProjection {
    runtime::Tensor values, ape;
    std::vector<std::pair<runtime::Tensor, runtime::Tensor>> rows;
};
struct DecodeGraphPlan {
    DecodeGraphPlan(runtime::Runtime &runtime, std::shared_ptr<cache::DeepseekV4CacheStorage> storage,
                    const DecodeGraphKey &key, size_t hidden_size, size_t topk);
    void prepare(runtime::Runtime &runtime, const InfinilmModel::Input &input,
                 const global_state::StaticHostInputs &host, const std::vector<cache::DeepseekV4Cache *> &states,
                 DecodeStaging *staging);

    std::shared_ptr<cache::DeepseekV4CacheStorage> storage;
    DecodeGraphRole role;
    runtime::Tensor tokens, hidden, metadata, starts, query_positions, slots;
    std::map<size_t, DecodeAttentionMetadata> attention;
    runtime::Tensor mqa_starts, mqa_ends, mqa_scores;
    std::vector<std::array<DecodeProjection, 2>> projections;
    std::shared_ptr<execution::graph::Graph> graph;
    InfinilmModel::Output output;
    void publish(const std::vector<cache::DeepseekV4Cache *> &states) const;
};
} // namespace infinilm::models::deepseek_v4
#endif
