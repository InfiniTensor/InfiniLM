#pragma once

#include <memory>
#include <vector>

#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class Embedding;
class RMSNorm;
class RoPE;
} // namespace infinilm::layers
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class Gemma4DecoderLayer;
class ProportionalRoPE;

/**
 * @brief gemma4_unified 文本主干（checkpoint 前缀 model.language_model.，S3 数值打通 / S4 拆分嵌入缩放）。
 *
 * forward：embed_tokens → ×√hidden（HF EmbeddedScaledWordEmbedding 语义）→ 逐层 → final norm。
 * S4 起把"嵌入 + ×√hidden"拆成 `embed_scaled` 独立入口：多模态路径需要在缩放后的
 * embeddings 上散射视觉/音频特征（HF：scale 在 masked_scatter 之前），再走 `forward_embeds`
 * （此时 inputs_embeds 已含缩放，不再重复乘）。
 * 双制式 RoPE 的实例由本类持有并下发给各层共享：
 *   滑窗层  → 框架 infinilm::layers::RoPE（θ=1e4，全维，GPT_NEOX）
 *   全局层  → ProportionalRoPE（θ=1e6，partial=0.25，表驱动）
 *
 * PP/TP：保留模板的 PP 骨架（第一段 bind embed_tokens、层区间按比例切分、末段 bind norm）；
 * 本阶段 forward 仅支持 PP=1（PP>1 在 forward 显式报错，加固项见施工图 DR-9）。
 */
class Gemma4TextModel : public infinilm::weights::ModelWeights {
public:
    Gemma4TextModel(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    const engine::distributed::RankInfo &rank,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config);

    // input.input_ids → embed(+scale) → layers → final norm
    infinilm::runtime::Tensor forward(const infinilm::InfinilmModel::Input &input,
                                      infinilm::global_state::ForwardContext &forward_context) const;

    // 已嵌入并完成 ×√hidden 的 hidden（S4 多模态散射后的 inputs_embeds 入口；不再重复乘 scale）。
    infinilm::runtime::Tensor forward_embeds(const infinilm::runtime::Tensor &inputs_embeds,
                                             const infinilm::runtime::Tensor &position_ids,
                                             infinilm::global_state::ForwardContext &forward_context) const;

    // HF EmbeddedScaledWordEmbedding 语义：embed_tokens(input_ids) × √hidden（按模型 dtype 取整）。
    infinilm::runtime::Tensor embed_scaled(const infinilm::runtime::Tensor &input_ids,
                                           infinilm::runtime::Runtime &runtime) const;

    size_t num_layers() const { return num_hidden_layers_; }
    size_t hidden_size() const { return hidden_size_; }

protected:
    std::shared_ptr<infinilm::layers::Embedding> embed_tokens_;
    std::vector<std::shared_ptr<Gemma4DecoderLayer>> layers_;
    std::shared_ptr<infinilm::layers::RMSNorm> norm_;
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope_;
    std::shared_ptr<ProportionalRoPE> global_rope_;

    size_t num_hidden_layers_{0};
    size_t hidden_size_{0};
    double embed_scale_{1.0};
    // P1-C：×√hidden 常量缩放张量按形状缓存（decode 固定形状 → 只 Fill 一次）。
    mutable infinilm::runtime::Tensor embed_scale_tensor_;
    int pp_size_{1};
};

} // namespace infinilm::models::gemma4_unified
