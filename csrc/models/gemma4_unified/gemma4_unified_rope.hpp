#pragma once

#include <memory>

#include "../../weights/weights.hpp"

namespace infinilm::models::gemma4_unified {

/**
 * @brief Proportional RoPE（gemma4 全局层专用，S3）。
 *
 * HF 的 rope_type="proportional"（full_attention，θ=1e6，partial_rotary_factor=0.25）：
 *   rope_angles = int(partial * head_dim) / 2           （12B: 64；tiny: 4）
 *   inv_freq[i] = 1 / θ^(2i / head_dim)   (i < rope_angles)
 *               = 0                       (i ≥ rope_angles)
 *   cos/sin 表按模型 dtype 在宿主预生成；forward 用 GPT_NEOX 半拆分配对：
 *   实际旋转维 = (i, i + head_dim/2), i < rope_angles（12B 为 0..63 与 256..319；
 *   不是"前 128 维"），其余维恒等（cos=1, sin=0）。
 *
 * 为什么不用框架 infinilm::layers::RoPE：框架频率分母恒为 rotary_dim 且尾段
 * 频率必非零，无法表达"分母=head_dim + 尾段零频率"的 proportional 语义
 * （E2 已实测公式一致，本类与 E2 公式同源）。
 *
 * 设备路径（与框架 RoPE 完全同构，2026-12-02 源码核实）：
 *   GPU 系（metax/nvidia/iluvatar/moore/cambricon/ascend/hygon）→ 打包表
 *     cos_sin_cache[max_seq, head_dim]（每行 = [cos 半 | sin 半]）+ infini::ops::RotaryEmbedding
 *     （metax 上实测可执行；框架所有模型在 metax 上都走这条路）。
 *   CPU → 分表 sin/cos + infini::ops::SeparateTableRope（注意：InfiniOps 的
 *     CUDA 版 separate_table_rope 硬性要求 NVIDIA（kernel.h: supports() 检查
 *     Backend::kDeviceType == kNvidia），metax 上不可用——这正是本类不能无条件
 *     走 SeparateTableRope 的原因）。
 */
class ProportionalRoPE : public infinilm::weights::ModelWeights {
public:
    /**
     * @param head_dim    旋转向量宽度（= 全局层 global_head_dim，表宽同值）
     * @param max_seq_len 预计算表的最大位置数（= text_config.max_position_embeddings）
     * @param theta       RoPE θ（gemma4 全局层为 1e6）
     * @param rope_angles 非零频率数（= int(partial*head_dim)/2）
     * @param dtype       表的数据类型（= 模型 dtype，与框架 RoPE 缓存一致）
     */
    ProportionalRoPE(infinilm::runtime::Runtime &runtime,
                     size_t head_dim,
                     size_t max_seq_len,
                     double theta,
                     size_t rope_angles,
                     const infinilm::runtime::DataType &dtype);

    /**
     * @brief 对 [.., heads, head_dim] 形状张量就地/非就地施加 proportional RoPE。
     * @param pos 位置张量（[seq] 或 [batch, seq]，与 qwen3 RoPE 用法一致）
     */
    infinilm::runtime::Tensor forward(infinilm::runtime::Runtime &runtime,
                                      const infinilm::runtime::Tensor &x,
                                      const infinilm::runtime::Tensor &pos,
                                      bool in_place = false) const;

    size_t head_dim() const { return head_dim_; }
    size_t rope_angles() const { return rope_angles_; }

    // B2（预注册 2026-12-10）：打包角度表 [cos|sin]（[max_seq, head_dim]，行内
    // 前半 cos / 后半 sin）的两个只读半拆分视图（[max_seq, head_dim/2]，行步长
    // = head_dim），供 decode 融合算子 gemma_qkv_post 使用，语义与框架 RoPE 的
    // packed 表拆分一致。
    infinilm::runtime::Tensor cos_view() const {
        return cos_sin_cache_->narrow({{1, 0, static_cast<int64_t>(head_dim_ / 2)}});
    }
    infinilm::runtime::Tensor sin_view() const {
        return cos_sin_cache_->narrow({{1, static_cast<int64_t>(head_dim_ / 2),
                                        static_cast<int64_t>(head_dim_ / 2)}});
    }

protected:
    infinilm::runtime::Tensor sin_cache_;
    infinilm::runtime::Tensor cos_cache_;
    infinilm::runtime::Tensor cos_sin_cache_; // GPU 系：打包表 [max_seq, head_dim]（[cos|sin] 行布局）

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
