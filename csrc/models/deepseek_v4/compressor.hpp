#if (defined(INFINILM_V4_CHANNEL_INT8) || defined(INFINILM_V4_PACKED_INT4))
#pragma once

#include "layers/linear/fused_linear.hpp"
#include "layers/normalization/rmsnorm.hpp"

namespace infinilm::models::deepseek_v4 {

class Compressor : public weights::ModelWeights {
public:
    Compressor(runtime::Runtime &runtime, size_t hidden, size_t head_dim, size_t ratio, double eps);

    // Concatenate the two BF16 C4 projections once during weight preparation.
    runtime::Tensor joined_weight(runtime::Runtime &runtime, const Compressor &indexer) const;

    // Returns normalized and rotated FP32 rows for packed cache storage.
    runtime::Tensor forward(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                            const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                            const runtime::Tensor &state, const runtime::Tensor &positions,
                            const runtime::Tensor &cos_sin,
                            const std::vector<size_t> &query_offsets, bool packed_projection) const;

    // Returns the C4 indexer's BF16 key with FP32 norm and rotary arithmetic.
    runtime::Tensor forward_index_key(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                                      const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                                      const runtime::Tensor &state, const runtime::Tensor &positions,
                                      const runtime::Tensor &cos_sin, const std::vector<size_t> &query_offsets,
                                      bool packed_projection, bool fuse_norm_rope,
                                      const runtime::Tensor &projected = {}) const;

    void store_paged(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                     const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                     const runtime::Tensor &state, const runtime::Tensor &positions,
                     const runtime::Tensor &cos_sin, const std::vector<size_t> &query_offsets,
                     const runtime::Tensor &slots, const runtime::Tensor &pages,
                     size_t page_tokens, bool packed_projection,
                     const runtime::Tensor &projected = {}) const;
    // C128 short verification with no compressed cache row to publish.
    void update_state(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                      const runtime::Tensor &state_slots, const runtime::Tensor &state,
                      const std::vector<size_t> &query_offsets, bool packed_projection) const;

    std::vector<std::shared_ptr<weights::ModelWeights>> loading_children() const override;

private:
    runtime::Tensor project_and_pool(runtime::Runtime &runtime, const runtime::Tensor &hidden_states,
                                     const runtime::Tensor &sources, const runtime::Tensor &state_slots,
                                     const runtime::Tensor &state,
                                     const std::vector<size_t> &query_offsets, bool packed_projection,
                                     const runtime::Tensor &projected = {}) const;

    size_t head_dim_;
    runtime::Tensor ape_;
    std::shared_ptr<layers::linear::GateUpParallelLinear> projection_;
    std::shared_ptr<layers::RMSNorm> norm_;
};

} // namespace infinilm::models::deepseek_v4
#endif
