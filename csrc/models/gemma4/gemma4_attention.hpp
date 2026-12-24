#pragma once

#include "../../weights/weights.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

namespace infinilm::cache {
class StaticKVCacheConfig;
}

namespace infinilm::engine::distributed {
struct RankInfo;
}

namespace infinilm::global_state {
struct ForwardContext;
struct AttentionMetadata;
} // namespace infinilm::global_state

namespace infinilm::layers {
class RMSNorm;
}

namespace infinilm::nn {
class ColumnParallelLinear;
class RowParallelLinear;
} // namespace infinilm::nn

namespace infinilm::models::gemma4 {

using Gemma4VisionMask = std::vector<std::vector<runtime::Tensor>>;

struct Gemma4AttentionSpec {
    size_t layer_idx{};
    size_t kv_owner{};
    size_t hidden_size{};
    size_t num_heads{}; // Total heads before tensor parallelism.
    size_t num_kv_heads{};
    size_t head_dim{};
    size_t sliding_window{}; // Zero denotes full attention.
    double rope_theta{10000.0};
    double rotary_factor{1.0};
    double rope_factor{1.0};
    double rms_norm_eps{1e-6};
    bool use_k_eq_v{};
    bool attention_bias{};
};

class Gemma4AttentionRope {
public:
    Gemma4AttentionRope(runtime::Runtime &runtime, size_t max_position_embeddings,
                        size_t head_dim, double theta, double rotary_factor,
                        double rope_factor, runtime::DataType dtype);

private:
    friend class Gemma4Attention;

    void apply(runtime::Runtime &runtime, const runtime::Tensor &positions,
               runtime::Tensor query, const std::optional<runtime::Tensor> &key) const;

    runtime::Tensor cos_sin_;
    double theta_;
    double rotary_factor_;
    double rope_factor_;
};

class Gemma4Attention : public weights::ModelWeights {
public:
    Gemma4Attention(runtime::Runtime &runtime, Gemma4AttentionSpec spec,
                    runtime::DataType dtype, std::shared_ptr<const Gemma4AttentionRope> rope,
                    const engine::distributed::RankInfo &rank);

    runtime::Tensor forward(const runtime::Tensor &hidden_states,
                            const runtime::Tensor &position_ids,
                            global_state::ForwardContext &forward_context,
                            const Gemma4VisionMask &vision_mask) const;

private:
    runtime::Tensor prefill(runtime::Runtime &runtime, const runtime::Tensor &query,
                            const runtime::Tensor &key, const runtime::Tensor &value,
                            runtime::Tensor key_cache, runtime::Tensor value_cache,
                            const global_state::AttentionMetadata &metadata,
                            const Gemma4VisionMask &vision_mask) const;
    runtime::Tensor decode(runtime::Runtime &runtime, const runtime::Tensor &query,
                           const runtime::Tensor &key, const runtime::Tensor &value,
                           const runtime::Tensor &key_cache, const runtime::Tensor &value_cache,
                           const global_state::AttentionMetadata &metadata) const;

    Gemma4AttentionSpec spec_;
    size_t local_heads_{};
    size_t local_kv_heads_{};
    std::vector<int64_t> window_;
    std::shared_ptr<const Gemma4AttentionRope> rope_;
    std::shared_ptr<nn::ColumnParallelLinear> q_proj_, k_proj_, v_proj_;
    std::shared_ptr<nn::RowParallelLinear> o_proj_;
    std::shared_ptr<layers::RMSNorm> q_norm_, k_norm_;
    runtime::Tensor unit_v_scale_;
};

std::vector<runtime::Tensor> allocate_gemma4_static_kv_cache(
    runtime::Runtime &runtime, const std::vector<Gemma4AttentionSpec> &layers,
    const cache::StaticKVCacheConfig &config, size_t max_position_embeddings,
    runtime::DataType dtype, const engine::distributed::RankInfo &rank);

} // namespace infinilm::models::gemma4
