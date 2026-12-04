#pragma once

#include <memory>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../models_registry.hpp"

namespace infinilm::models::gemma4_unified {

class Gemma4UnifiedModel;

/**
 * @brief gemma4_unified（复合多模态，encoder-free）顶层模型 — S3 文本数值打通。
 *
 * 已实现：
 *  - 权重树（S2）：model.language_model.* / model.vision_embedder.* /
 *    model.embed_vision.embedding_projection / model.embed_audio.embedding_projection /
 *    lm_head（tied，由 python 加载器的 tie 特例填充，见操作卡）；
 *  - forward：model 前向（文本）→ packed prefill 末 token gather（与 TextCausalLM 一致）
 *    → lm_head → 最终 softcap（cap·tanh(x/cap)，tanh 用 InfiniOps metax Tanh 算子，R9）；
 *  - reset_cache：逐层异构 KV 分配（滑窗层 head_dim/KV 头 vs 全局层 global_head_dim/1 头；
 *    仅 STATIC backend）。
 *
 * 状态：S4 视觉链路（device 端双向 mask prefill + 真滑窗）与 S5 音频链路均已实现并验收（tiny + 12B）；S6：测试 + PR。
 */
class Gemma4UnifiedForConditionalGeneration : public InfinilmModel {
public:
    Gemma4UnifiedForConditionalGeneration(
        infinilm::runtime::Runtime &runtime,
        std::shared_ptr<infinilm::config::ModelConfig> model_config,
        const engine::distributed::RankInfo &rank,
        backends::AttentionBackend attention_backend,
        const layers::moe::EPConfig &ep_config);

    Output forward(const Input &input,
                   global_state::ForwardContext &forward_context) const override;

    void reset_cache(const cache::CacheConfig *cache_config,
                     global_state::ForwardContext &forward_context,
                     backends::AttentionBackend attention_backend,
                     const engine::distributed::RankInfo &rank) override;

    // STATIC 后端的 static_prefill_host/decode 元数据只在模型承诺"请求状态仅在普通
    // KV cache 里"时才由 rank worker 准备（rank_worker.cpp）；gemma4_unified 的请求
    // 状态只有 KV cache（视觉特征属于输入），因此开启（先例：TextCausalLM 模板
    // text_causal_lm.hpp 覆写同名虚函数；注：qwen3_vl 顶层未覆写此虚函数，S3 操作卡核对记录）。
    bool supports_kv_only_prepare() const override { return true; }

protected:
    std::shared_ptr<Gemma4UnifiedModel> model_;
    std::shared_ptr<infinilm::layers::linear::ReplicatedLinear> lm_head_;
    double softcap_{0.0};                        // final_logit_softcapping；<=0 表示不做 softcap（HF None 语义）
    infinilm::runtime::Tensor last_token_shift_; // int32 [-1]，packed prefill 末 token gather 用
    // P1-C：softcap 两个常量缩放张量（1/cap 与 cap）按形状缓存（decode 固定形状 → 只 Fill 一次）。
    mutable infinilm::runtime::Tensor softcap_scale_inv_;
    mutable infinilm::runtime::Tensor softcap_scale_;
};

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
