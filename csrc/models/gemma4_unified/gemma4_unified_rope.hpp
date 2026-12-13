#pragma once

#include <cassert>
#include <memory>

#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * @brief Proportional RoPE (gemma4 global layers only, S3).
 *
 * HF rope_type="proportional" (full_attention, theta=1e6,
 * partial_rotary_factor=0.25):
 *   rope_angles = int(partial * head_dim) / 2           (12B: 64; tiny: 4)
 *   inv_freq[i] = 1 / theta^(2i / head_dim)   (i < rope_angles)
 *               = 0                           (i >= rope_angles)
 * The cos/sin tables are precomputed on the host in the model dtype; forward
 * applies GPT_NEOX half-split pairing: the actually rotated dimensions are
 * (i, i + head_dim/2), i < rope_angles (for 12B: 0..63 paired with
 * 256..319; not "the first 128 dimensions"), and the remaining dimensions
 * are identity (cos=1, sin=0).
 *
 * Why not the framework infinilm::layers::RoPE: the framework always uses
 * rotary_dim as the frequency denominator and requires nonzero tail
 * frequencies, so it cannot express the proportional semantics
 * (denominator=head_dim plus a zero-frequency tail). The formula is the one
 * verified in E2, and this class shares it.
 *
 * Device paths (isomorphic to the framework RoPE, verified against its source
 * on 2026-12-02):
 *   GPU family (metax/nvidia/iluvatar/moore/cambricon/ascend/hygon) -> packed
 *     table cos_sin_cache[max_seq, head_dim] (each row = [cos half | sin
 *     half]) + infini::ops::RotaryEmbedding (verified to run on metax; all
 *     framework models take this path on metax).
 *   CPU -> separate sin/cos tables + infini::ops::SeparateTableRope (note:
 *     the CUDA implementation of separate_table_rope requires NVIDIA
 *     (kernel.h: supports() checks Backend::kDeviceType == kNvidia) and does
 *     not work on metax, which is exactly why this class cannot
 *     unconditionally use SeparateTableRope).
 */
class ProportionalRoPE : public infinilm::weights::ModelWeights {
public:
    /**
     * @param head_dim    rotated vector width (= global_head_dim of global
     *                    layers; the table width is the same)
     * @param max_seq_len number of positions in the precomputed tables
     *                    (= text_config.max_position_embeddings)
     * @param theta       RoPE theta (1e6 for gemma4 global layers)
     * @param rope_angles number of nonzero frequencies
     *                    (= int(partial*head_dim)/2)
     * @param dtype       table dtype (= model dtype, consistent with the
     *                    framework RoPE cache)
     */
    ProportionalRoPE(infinilm::runtime::Runtime &runtime,
                     size_t head_dim,
                     size_t max_seq_len,
                     double theta,
                     size_t rope_angles,
                     const infinilm::runtime::DataType &dtype);

    /**
     * @brief Apply proportional RoPE to a [.., heads, head_dim] tensor,
     *        in place or out of place.
     * @param pos position tensor ([seq] or [batch, seq], as in the qwen3
     *            RoPE usage)
     */
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x,
                                      const infinilm::runtime::Tensor &pos,
                                      bool in_place = false) const;

    size_t head_dim() const { return head_dim_; }
    size_t rope_angles() const { return rope_angles_; }

    // B2 (pre-registered 2026-12-10): the two read-only half views of the
    // packed angle table [cos|sin] ([max_seq, head_dim], first half cos and
    // second half sin per row) as [max_seq, head_dim/2] with row stride
    // head_dim, consumed by the decode fused op gemma_qkv_post; the semantics
    // match the packed-table split of the framework RoPE.
    infinilm::runtime::Tensor cos_view() const {
        assert(cos_sin_cache_ && "ProportionalRoPE views require the packed GPU table");
        return cos_sin_cache_->narrow({{1, 0, static_cast<int64_t>(head_dim_ / 2)}});
    }
    infinilm::runtime::Tensor sin_view() const {
        assert(cos_sin_cache_ && "ProportionalRoPE views require the packed GPU table");
        return cos_sin_cache_->narrow({{1, static_cast<int64_t>(head_dim_ / 2),
                                        static_cast<int64_t>(head_dim_ / 2)}});
    }

protected:
    infinilm::runtime::Tensor sin_cache_;
    infinilm::runtime::Tensor cos_cache_;
    // GPU family: packed table [max_seq, head_dim] with [cos|sin] row layout.
    infinilm::runtime::Tensor cos_sin_cache_;

private:
    infinilm::runtime::Device device_;
    infinilm::runtime::Runtime *construction_owner_ = nullptr;
    size_t head_dim_;
    size_t max_seq_len_;
    double theta_;
    size_t rope_angles_;
    infinilm::runtime::DataType dtype_;
};

} // namespace infinilm::models::gemma4_unified
