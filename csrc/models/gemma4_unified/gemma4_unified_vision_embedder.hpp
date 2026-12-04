#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class LayerNorm;
}

namespace infinilm::models::gemma4_unified {

/**
 * @brief gemma4 视觉 patch 塔（checkpoint 前缀 model.vision_embedder.，S4-2 实现 forward）。
 *
 * HF 类名 Gemma4UnifiedVisionEmbedder 的 patch 部分；encoder-free：
 *   patch_ln1(LN) → patch_dense(Linear+bias) → patch_ln2(LN)
 *   → +因子化 2D pos（pos_embedding[x][0]+[y][1]，无效位置 (-1,-1) 置 0）
 *   → pos_norm(LN)
 * （其后的无权重 RMSNorm 与 embedding_projection 由 model.embed_vision 子树承担。）
 *
 * 输入约定（S4-2）：
 *   pixel_values       [n_patches, patch_dim]（= 模型 dtype；metax 无 Cast 实现，不做事后转换）
 *   image_position_ids [n_patches, 2] int64：**已由处理器 clamp(min=0)** 的 (x, y) 坐标。
 *     HF 的 clamp 与 valid 乘法属于输入预处理：-1 padding 行位于末尾，最终按 span 裁剪丢弃，
 *     不影响存活的 patch（数值等价，披露见 PR/REFERENCE）。
 *
 * checkpoint 事实（E1 实测，tiny）：
 *   patch_ln1.{weight,bias}   [patch_dim=6912]      patch_dim = (patch_size*pooling_kernel_size)^2*3
 *   patch_dense.{weight,bias} [mm_embed_dim, patch_dim] / [mm_embed_dim]
 *   patch_ln2.{weight,bias}   [mm_embed_dim]
 *   pos_embedding             [mm_posemb_size, 2, mm_embed_dim]（裸参数，无 .weight 后缀）
 *   pos_norm.{weight,bias}    [mm_embed_dim]
 *
 * eps 说明：HF 这里用 torch nn.LayerNorm 默认 eps=1e-5（不是 vision_config.rms_norm_eps，
 * 后者只服务于无权重 RMSNorm 前置层）——S4 数值对齐时保持不变。
 */
class Gemma4VisionPatchTower : public infinilm::weights::ModelWeights {
public:
    Gemma4VisionPatchTower(infinilm::runtime::Runtime &runtime,
                           std::shared_ptr<infinilm::config::ModelConfig> vision_config,
                           const engine::distributed::RankInfo &rank);

    // 单图 patch 塔前向：返回 [n_patches, mm_embed_dim]（含末尾 padding 行，由调用方按 span 裁剪）。
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &pixel_values,
                                      const infinilm::runtime::Tensor &image_position_ids) const;

    size_t patch_dim() const { return patch_dim_; }
    size_t mm_embed_dim() const { return mm_embed_dim_; }
    size_t mm_posemb_size() const { return mm_posemb_size_; }

protected:
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln1_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> patch_dense_;
    std::shared_ptr<infinilm::layers::LayerNorm> patch_ln2_;
    infinilm::runtime::Tensor pos_embedding_;
    std::shared_ptr<infinilm::layers::LayerNorm> pos_norm_;

    size_t patch_dim_{0};
    size_t mm_embed_dim_{0};
    size_t mm_posemb_size_{0};
    infinilm::runtime::DataType dtype_{infinilm::runtime::DataType::kFloat32};
};

} // namespace infinilm::models::gemma4_unified
