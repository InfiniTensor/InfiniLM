#if defined(INFINILM_V4_BLOCK_FP8)
#pragma once

#include "../../engine/distributed/communication_group.hpp"
#include "../../layers/linear/base_linear.hpp"
#include "deepseek_v4_indexer.hpp"

#include <map>

namespace infinilm::models::deepseek_v4 {
struct MlaSchedule {
    runtime::Tensor lengths, metadata, splits;
    std::optional<runtime::Tensor> extra_lengths;
};
// One schedule per compression ratio and decoder chunk in a forward.
using MlaSchedules = std::map<std::pair<size_t, size_t>, MlaSchedule>;

class DeepseekV4Attention : public weights::ModelWeights {
public:
    DeepseekV4Attention(runtime::Runtime &runtime, const config::ModelConfig &config, size_t layer,
                        const engine::distributed::RankInfo &rank);
    std::vector<std::shared_ptr<weights::ModelWeights>> loading_children() const override {
        auto result = ModelWeights::loading_children();
        result.push_back(wqkv_a_);
        return result;
    }
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &x,
                            const std::vector<size_t> &starts, const std::vector<cache::DeepseekV4LayerState *> &states,
                            const std::vector<runtime::Tensor> &positions, const runtime::Tensor &query_positions, const runtime::Tensor &table,
                            size_t sequence, size_t offset, MlaSchedules &schedules) const;
    runtime::Tensor forward_prepared(runtime::Runtime &runtime, const runtime::Tensor &x,
                                     DecodeGraphPlan &plan, size_t layer, const runtime::Tensor &table, MlaSchedules &schedules,
                                     bool defer_reduce = false, const DeepseekV4QueryInput &packed = {}) const;
    bool accepts_packed_input() const;
    size_t ratio() const { return ratio_; }

private:
    struct Projection {
        runtime::Tensor query, raw, compressed;
        DeepseekV4Indexer::Projection indexed;
        bool pools_stored{false};
    };
    Projection project(runtime::Runtime &runtime, const runtime::Tensor &x, const runtime::Tensor &positions,
                       const runtime::Tensor &table, bool select, const DecodeGraphPlan *plan = nullptr,
                       const runtime::Tensor &raw_cache = {}, const DeepseekV4QueryInput &packed = {}, size_t layer = 0) const;
    runtime::Tensor output_projection(runtime::Runtime &runtime, runtime::Tensor out,
                                      const runtime::Tensor &positions, const runtime::Tensor &table, bool defer_reduce = false) const;
    size_t heads_, groups_, o_rank_, ratio_, window_;
    double eps_;
    infinicclComm_t communicator_;
    runtime::Tensor q_norm_, kv_norm_, wo_a_, wo_a_scale_, sink_, compressor_proj_;
    std::shared_ptr<nn::BaseLinear> wqkv_a_, wq_b_, wo_b_;
    std::shared_ptr<DeepseekV4Compressor> compressor_;
    std::shared_ptr<DeepseekV4Indexer> indexer_;
};
} // namespace infinilm::models::deepseek_v4
#endif
#if defined(INFINILM_V4_FULL_INT8)
#pragma once

#include "config/model_config.hpp"
#include "deepseek_v4_ops.hpp"
#include "engine/distributed/communication_group.hpp"
#include "layers/normalization/rmsnorm.hpp"

namespace infinilm::models::deepseek_v4 {

struct RequestRange {
    size_t token, length, past;
};

struct CompressedBatch {
    Tensor slots, state_blocks;
    Tensor shared_indices, shared_lengths, window_rope;
    int64_t speculative_tokens = 0;
    bool use_all_compressed_rows = false;
    Tensor local_index_offsets;
    std::optional<Tensor> index_pages, index_contexts;
    size_t index_first = 0, index_rows = 0;
};

struct CompressionRope {
    Tensor sin, cos, packed;
};

struct RotaryTables {
    std::shared_ptr<layers::RoPE> rope;
    std::vector<double> frequencies;
    size_t offset;
};

RotaryTables make_rotary_tables(Runtime &runtime, const config::ModelConfig &cfg,
                                bool compress_layer);

class Attention final : public ModelWeights {
public:
    Attention(Runtime &runtime, const config::ModelConfig &cfg,
              const engine::distributed::RankInfo &rank, RotaryTables rotary, size_t compress_ratio);
    Tensor reset_cache(Runtime &runtime, size_t pages, size_t page_size);
    void set_compression_rope(CompressionRope tables) { compression_rope_ = std::move(tables); }
    Tensor forward(Runtime &runtime, const Tensor &hidden, const Tensor &positions,
                   const Tensor &slots, const Tensor &blocks, const Tensor &cache,
                   const Tensor &input_offsets, const CompressedBatch &compressed,
                   const std::optional<Tensor> &context_lens,
                   const std::vector<RequestRange> &requests) const;

private:
    size_t hidden_, heads_, dim_, q_rank_, o_rank_, window_;
    float epsilon_;
    infinicclComm_t comm_;
    RotaryTables rotary_;
    Tensor sink_, wq_a_, wkv_, unit_norm_;
    size_t compress_ratio_;
    Tensor compression_projection_, compression_ape_, compression_gamma_;
    Tensor index_query_, index_ape_, index_gamma_, index_kv_, index_state_;
    Tensor compression_state_, compressed_kv_, sparse_kv_;
    CompressionRope compression_rope_;
    std::shared_ptr<SmoothProjection> wq_b_, wo_a_, wo_b_;
    std::shared_ptr<layers::RMSNorm> q_norm_, kv_norm_;
};

} // namespace infinilm::models::deepseek_v4
#endif
