#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * @brief gemma4 多模态嵌入投影（checkpoint 前缀 model.embed_vision / model.embed_audio）。
 *
 * HF Gemma4UnifiedMultimodalEmbedder：**无权重 RMSNorm（with_scale=False，eps=多模态配置的
 * rms_norm_eps）→ Linear 投影（无 bias）**。
 * checkpoint 仅存线性权重 `embedding_projection.weight`；RMSNorm 无参数（内部全 1 常量，不 bind）。
 *
 * S4-2 起提供 forward；视觉（vision_config.rms_norm_eps）与音频（audio_config.rms_norm_eps）
 * 各实例化一份、eps 分别传入。
 */
class Gemma4EmbeddingProjection : public infinilm::weights::ModelWeights {
public:
    Gemma4EmbeddingProjection(infinilm::runtime::Runtime &runtime,
                              size_t in_dim,
                              size_t out_dim,
                              double rms_norm_eps,
                              const infinilm::runtime::DataType &dtype);

    // x [*, in_dim] → 无权重 RMSNorm → Linear → [*, out_dim]
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x) const;

    size_t in_dim() const { return in_dim_; }
    size_t out_dim() const { return out_dim_; }

protected:
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> embedding_projection_;
    infinilm::runtime::Tensor pre_norm_ones_; // 无权重 RMSNorm 的全 1 权重（不参与 state_dict）

    size_t in_dim_{0};
    size_t out_dim_{0};
    double rms_norm_eps_{1e-6};
};

} // namespace infinilm::models::gemma4_unified
