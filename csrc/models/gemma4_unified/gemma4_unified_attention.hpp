#pragma once

#include <memory>
#include <vector>

#include "../../layers/linear/linear.hpp"
#include "../../models/infinilm_model.hpp"
#include "../../weights/weights.hpp"

namespace infinilm::layers {
class RMSNorm;
class RoPE;
} // namespace infinilm::layers
namespace infinilm::layers::attention {
class AttentionLayer;
}
namespace infinilm::layers::moe {
struct EPConfig;
}

namespace infinilm::models::gemma4_unified {

class ProportionalRoPE;

/**
 * @brief gemma4 自定义 Attention（S4：STATIC prefill 自定义加性 mask）。
 *
 * 按 layer_types[layer_idx] 解析两种层型（config-driven，tiny/12B 同一代码路径）：
 *   滑窗层 sliding_attention：head_dim=config.head_dim，KV 头=num_key_value_heads，
 *                             q/k/v 融合为单 GEMM（QKVParallelLinear，P1-A；训练权重仍按
 *                             checkpoint 原始键名 q_proj/k_proj/v_proj 注册，权重键不变）；
 *                             RoPE=标准（θ=1e4 全维，复用框架 RoPE）
 *   全局层 full_attention：   head_dim=config.global_head_dim，KV 头=num_global_key_value_heads，
 *                             无 v_proj（attention_k_eq_v：v = v_norm(k_proj(x))，v_norm 无权重）；
 *                             RoPE=proportional（θ=1e6，表驱动，ProportionalRoPE）
 *
 * 数值语义（HF 对齐，逐条钉死）：
 *   scaling = 1.0（不是 1/√d）；q/k norm 可学习（RMSNorm）；softmax 由注意力实现内部做、fp32 累加
 *   （与框架 STATIC generic 路径同一算子链）。
 *
 * S4 变化（R8 关闭 + 视觉双向 mask，对应施工图 DR-3）：
 *   seq_len > 1 的 prefill 改走模型内自定义实现（`forward_static_prefill_`）：
 *     - 与框架 StaticAttentionImpl 的 generic 路径逐算子同构（GEMM→加性 mask→Softmax→GEMM；
 *       未来可见性全由加性 -inf mask 决定——框架的 Tril(scores) 预清零已移除，防回退见 .cpp），
 *       文本数值与 S3 完全一致（判分语料上为同一算子序列）；
 *     - 加性 mask 在 device 端构造：因果（Fill+Triu）∪ 左滑窗（Fill+Tril，真滑窗，R8）
 *       ∪ 视觉块双向（按 forward_context.mm_metadata.visual_token_ranges 将块内 mask 置 0，
 *         device 端 Copy，全程不落 CPU——符合"禁 operator-level CPU fallback"）；
 *     - KV cache 更新（含逐层异构几何）在模型内完成，与框架 do_kv_cache_update 相同做法。
 *   seq_len == 1 的 decode 走模型内自定义路径（P1-D，`forward_static_decode_`）：
 *     - 与框架 StaticAttentionImpl 的 generic decode 逐算子同构（GEMM→Softmax→GEMM），
 *       total ≤ window 时与旧（框架）路径位级一致；
 *     - 滑窗层按 HF 语义把 KV 读取截断到最近 sliding_window 个 token
 *       （可见集 = [max(0, total-W), total)，与 prefill 的 Tril(d=past-W) 掩码公式一致），
 *       修复台账 L1（旧实现 decode 不截窗、总长>W 时语义偏差 + 多读 KV）；
 *     - batch=1 / 静态 cache 容量 1 / 元数据快照齐全等前置条件不满足时回退框架 AttentionLayer
 *       （行为与 P1-D 之前完全一致）。
 *
 * 限制（显式失败而非静默错配）：STATIC 后端、单请求（batch=1）prefill、KV cache 与模型同 dtype、
 * 视觉块 prefill 要求 past==0（提示词一次性 prefill）、图记录模式（isGraphRecording）下不可用。
 */
class Gemma4Attention : public infinilm::weights::ModelWeights {
public:
    Gemma4Attention(infinilm::runtime::Runtime &runtime,
                    std::shared_ptr<infinilm::config::ModelConfig> model_config,
                    size_t layer_idx,
                    const engine::distributed::RankInfo &rank,
                    backends::AttentionBackend attention_backend,
                    const layers::moe::EPConfig &ep_config,
                    std::shared_ptr<infinilm::layers::RoPE> sliding_rope,
                    std::shared_ptr<ProportionalRoPE> global_rope);

    infinilm::runtime::Tensor forward(
        const infinilm::runtime::Tensor &positions,
        const infinilm::runtime::Tensor &hidden_states,
        infinilm::global_state::ForwardContext &forward_context) const;

    // P1-A：QKV 融合投影不新增 checkpoint 前缀（拆分权重 q_proj/k_proj/v_proj 经 register_fn
    // 直接注册到本节点），但它必须参加 process_weights_after_loading 遍历（pre_transpose/量化
    // 重排后重建拆分视图）。机制与主线 qwen3_attention.hpp 的 loading_children 覆写一致。
    std::vector<std::shared_ptr<infinilm::weights::ModelWeights>> loading_children() const override {
        auto result = infinilm::weights::ModelWeights::loading_children();
        if (qkv_proj_) {
            result.push_back(qkv_proj_);
        }
        return result;
    }

    bool is_sliding() const { return is_sliding_; }
    size_t layer_idx() const { return layer_idx_; }
    size_t head_dim() const { return head_dim_; }
    size_t num_attention_heads() const { return num_attention_heads_; }
    size_t num_key_value_heads() const { return num_key_value_heads_; }

protected:
    // S4：STATIC 后端的自定义 prefill（因果 + 真滑窗 + 视觉块双向 mask，device 端构造）。
    // q/k/v 输入均为未经 AttentionLayer 的 [1, seq, heads, head_dim] 张量（RoPE 后）。
    infinilm::runtime::Tensor forward_static_prefill_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_4d,
        const infinilm::runtime::Tensor &k_4d,
        const infinilm::runtime::Tensor &v_4d,
        infinilm::global_state::ForwardContext &forward_context) const;

    // P1-D：STATIC 后端的自定义 decode（滑窗层窗口截断；q/k/v 为 RoPE 后的
    // [1, 1, heads, head_dim] 张量）。前置条件不满足时回退框架 AttentionLayer。
    infinilm::runtime::Tensor forward_static_decode_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q_4d,
        const infinilm::runtime::Tensor &k_4d,
        const infinilm::runtime::Tensor &v_4d,
        infinilm::global_state::ForwardContext &forward_context) const;

    // B2（预注册 2026-12-10）：decode 融合快速路径——q/k/v 三路 RMSNorm + q/k RoPE +
    // KV cache 写入合并为单个 InfiniOps 算子 gemma_qkv_post。前置条件与
    // forward_static_decode_ 相同；任一不满足返回空 Tensor（调用方回退逐算子路径）。
    infinilm::runtime::Tensor forward_static_decode_fused_(
        infinilm::runtime::Runtime &runtime,
        const infinilm::runtime::Tensor &q,
        const infinilm::runtime::Tensor &k,
        const infinilm::runtime::Tensor &v,
        const infinilm::runtime::Tensor &positions,
        infinilm::global_state::ForwardContext &forward_context) const;

    // 全局层：分立 q/k 投影（无 v_proj，attention_k_eq_v）。
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> q_proj_;
    std::shared_ptr<infinilm::layers::linear::ColumnParallelLinear> k_proj_;
    // 滑窗层：q/k/v 融合单 GEMM（P1-A）。权重以 q_proj.weight / k_proj.weight / v_proj.weight
    // 三组键名注册；本对象本身不占 checkpoint 前缀，经 loading_children() 参加加载后处理。
    std::shared_ptr<infinilm::layers::linear::QKVParallelLinear> qkv_proj_;
    std::shared_ptr<infinilm::layers::linear::RowParallelLinear> o_proj_;
    std::shared_ptr<infinilm::layers::RMSNorm> q_norm_;
    std::shared_ptr<infinilm::layers::RMSNorm> k_norm_;

    std::shared_ptr<infinilm::layers::attention::AttentionLayer> attn_;
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope_;
    std::shared_ptr<ProportionalRoPE> global_rope_;
    infinilm::runtime::Tensor v_norm_ones_; // 全层无权重 v_norm 的全 1 权重（不参与 state_dict）

    size_t layer_idx_{0};
    size_t head_dim_{0};
    size_t num_attention_heads_{0};
    size_t num_key_value_heads_{0};
    size_t sliding_window_{0};
    double rms_norm_eps_{0.0};
    bool is_sliding_{false};
    ::infinilm::backends::AttentionBackend attention_backend_;
};

} // namespace infinilm::models::gemma4_unified
