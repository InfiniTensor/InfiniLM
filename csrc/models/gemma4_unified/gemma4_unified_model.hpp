#pragma once

#include <cstdint>
#include <memory>

#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class Gemma4TextModel;
class Gemma4VisionPatchTower;
class Gemma4EmbeddingProjection;

/**
 * @brief gemma4_unified 的 "model" 子树（checkpoint 键名前缀 model.）。
 *
 * 绑定关系（DR-1：按 checkpoint 原始键名，不改名）：
 *   model.language_model.*                 文本主干（embed_tokens/layers.N/norm）
 *   model.vision_embedder.*                视觉 patch 塔（patch_ln1/patch_dense/patch_ln2/pos_embedding/pos_norm）
 *   model.embed_vision.embedding_projection.weight  视觉投影（RMSNorm(no scale，无权重)→Linear，无 bias）
 *   model.embed_audio.embedding_projection.weight   音频投影（同上；仅当根 config 含 audio_config 对象）
 *
 * 版本：S3=文本链路；S4-2=视觉散射（visual_token_ranges / image_position_ids）；
 *       S5=音频散射——音频占位符（audio_token_id）位置由模型内扫描 input_ids 求得，
 *       语义与 HF Gemma4UnifiedModel.get_placeholder_mask 同源（先例与合规说明见 .cpp 注释）。
 */
class Gemma4UnifiedModel : public infinilm::weights::ModelWeights {
public:
    Gemma4UnifiedModel(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       const engine::distributed::RankInfo &rank,
                       backends::AttentionBackend attention_backend,
                       const layers::moe::EPConfig &ep_config);

    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

protected:
    std::shared_ptr<Gemma4TextModel> language_model_;
    std::shared_ptr<Gemma4VisionPatchTower> vision_embedder_;
    std::shared_ptr<Gemma4EmbeddingProjection> embed_vision_;
    std::shared_ptr<Gemma4EmbeddingProjection> embed_audio_;
    // S5：音频占位符 token id（HF Gemma4UnifiedConfig.audio_token_id，v5.10.0 dataclass 默认 258881；
    // config.json 未序列化该键时按 HF 默认值执行）。
    int64_t audio_token_id_{258881};
};

} // namespace infinilm::models::gemma4_unified
