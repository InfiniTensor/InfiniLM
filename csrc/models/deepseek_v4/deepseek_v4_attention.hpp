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
