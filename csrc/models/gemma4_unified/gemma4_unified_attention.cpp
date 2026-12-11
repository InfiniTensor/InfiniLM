#include "gemma4_unified_attention.hpp"

#include <cstdint>
#include <exception>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include <base/gemm.h>
#include <base/gemma_qkv_post.h>
#include <base/gemma_softmax_gemv.h>

#include "runtime/custom_types.h"
#include "runtime/device.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"

#include "../../execution/submit.hpp"
#include "../../layers/attention/backends/attention_layer.hpp"
#include "../../layers/linear/linear.hpp"
#include "../../layers/normalization/rmsnorm.hpp"
#include "../../layers/rotary_embedding/rope.hpp"
#include "../../models/models_registry.hpp"
#include "gemma4_unified_rope.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// 无权重 RMSNorm（HF with_scale=False）：复用 RmsNorm op + 全 1 权重。
// 权重张量为内部常量（不 bind、不参与 state_dict/加载校验）。
Tensor make_ones_1d(Runtime &runtime, size_t width, const DataType &dtype) {
    auto device_tensor = Tensor::empty(runtime, {width}, dtype);
    const auto cpu_device = Device(Device::Type::kCpu, 0);
    try {
        if (dtype == DataType::kFloat32) {
            std::vector<float> ones(width, 1.0f);
            auto host = Tensor::from_blob(ones.data(), {width}, dtype, cpu_device);
            device_tensor->copy_from(runtime, host);
        } else if (dtype == DataType::kBFloat16) {
            std::vector<bf16_t> ones(width, ::utils::cast<bf16_t, float>(1.0f));
            auto host = Tensor::from_blob(ones.data(), {width}, dtype, cpu_device);
            device_tensor->copy_from(runtime, host);
        } else if (dtype == DataType::kFloat16) {
            std::vector<fp16_t> ones(width, ::utils::cast<fp16_t, float>(1.0f));
            auto host = Tensor::from_blob(ones.data(), {width}, dtype, cpu_device);
            device_tensor->copy_from(runtime, host);
        } else {
            throw std::runtime_error("gemma4_unified: unsupported dtype for scale-free RMSNorm");
        }
        runtime.syncStream();
    } catch (...) {
        if (runtime.device().type() != Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
    return device_tensor;
}

Tensor scale_free_rmsnorm(Runtime &runtime, const Tensor &x, const Tensor &ones, float eps) {
    auto y = Tensor::empty(runtime, x->shape(), x->dtype());
    infinilm::execution::submit<infini::ops::RmsNorm>(
        runtime, infini::ops::RmsNorm::DefaultConfig(runtime.device().type()),
        x, ones, eps, y);
    INFINILM_TRACE_OP(RMSNorm, y);
    return y;
}

// 把加性 mask 的 [start, start+span) 方块整块置 0（视觉块内双向可见）。
// device 端构造：Fill(0) 小常量块 → Copy 到 mask 子视图（与框架 KV cache 子视图 Copy 相同做法）。
// 视觉块 prefill 只允许 past==0（提示词一次性 prefill），故查询行下标与键列下标同为 [start, end)。
void zero_vision_block(Runtime &runtime, const Tensor &mask, size_t start, size_t span) {
    if (span == 0) {
        return;
    }
    const auto device_type = runtime.device().type();
    auto zeros = Tensor::empty(runtime, {span, span}, mask->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(device_type), zeros, 0.0, zeros);
    auto destination = mask->narrow({{0, start, span}, {1, start, span}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), zeros, false, destination);
}

} // namespace

Gemma4Attention::Gemma4Attention(
    infinilm::runtime::Runtime &runtime,
    std::shared_ptr<infinilm::config::ModelConfig> model_config,
    size_t layer_idx,
    const engine::distributed::RankInfo &rank,
    backends::AttentionBackend attention_backend,
    const layers::moe::EPConfig &ep_config,
    std::shared_ptr<infinilm::layers::RoPE> sliding_rope,
    std::shared_ptr<ProportionalRoPE> global_rope)
    : layer_idx_(layer_idx), attention_backend_(attention_backend) {
    (void)ep_config; // 无 MoE
    models::validate_runtime_construction(model_config, runtime, rank);
    if (attention_backend != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "gemma4_unified currently supports the STATIC attention backend only "
            "(S4 custom prefill mask path)");
    }
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        rms_norm_eps_ = model_config->get<double>("rms_norm_eps");
        num_attention_heads_ = model_config->get<size_t>("num_attention_heads");
        sliding_window_ = model_config->get_or<size_t>("sliding_window", 1024);

        const auto layer_types = model_config->get<std::vector<std::string>>("layer_types");
        if (layer_idx_ >= layer_types.size()) {
            throw std::invalid_argument(
                "gemma4_unified layer_types is shorter than num_hidden_layers");
        }
        const std::string &layer_type = layer_types[layer_idx_];
        if (layer_type == "sliding_attention") {
            is_sliding_ = true;
        } else if (layer_type == "full_attention") {
            is_sliding_ = false;
        } else {
            throw std::invalid_argument(
                "gemma4_unified unsupported layer type: " + layer_type);
        }

        // 层型驱动的维度解析（config-driven，tiny 与 12B 共用同一路径）：
        //   sliding：head_dim + num_key_value_heads + qkv 融合投影（P1-A）+ 标准 RoPE
        //   full：   global_head_dim + num_global_key_value_heads，无 v_proj（attention_k_eq_v）
        head_dim_ = is_sliding_
                      ? model_config->get<size_t>("head_dim")
                      : model_config->get_or<size_t>("global_head_dim", model_config->get<size_t>("head_dim"));
        num_key_value_heads_ = is_sliding_
                                 ? model_config->get<size_t>("num_key_value_heads")
                                 : model_config->get_or<size_t>("num_global_key_value_heads",
                                                                model_config->get<size_t>("num_key_value_heads"));
        if (num_key_value_heads_ == 0 || num_attention_heads_ % num_key_value_heads_ != 0) {
            throw std::invalid_argument(
                "gemma4_unified attention requires num_attention_heads divisible by the layer's KV heads");
        }
        const bool attention_bias = model_config->get_or<bool>("attention_bias", false);
        if (attention_bias) {
            // checkpoint（tiny 实测）没有 q/k/v/o bias；12B 预期相同。若未来出现带 bias 的
            // gemma4 变体，这里显式失败而不是静默少加载。
            throw std::invalid_argument(
                "gemma4_unified checkpoints carry no attention bias; attention_bias=true is unsupported");
        }
        const size_t tp_rank = static_cast<size_t>(rank.tp_rank);
        const size_t tp_size = static_cast<size_t>(rank.tp_size);
        if (tp_size > 1) {
            // 全局层 KV=1 头的复制语义需要 QKVParallelLinear 式的加载期分片（DR-9 加固项）；
            // 当前显式拒绝而不是静默错配。
            throw std::invalid_argument(
                "gemma4_unified attention currently supports TP=1 only "
                "(tensor-parallel hardening is tracked as DR-9 in the design doc)");
        }
        const size_t q_dim = num_attention_heads_ * head_dim_;
        const size_t kv_dim = num_key_value_heads_ * head_dim_;
        if (q_dim % tp_size != 0 || kv_dim % tp_size != 0) {
            throw std::invalid_argument(
                "gemma4_unified attention TP geometry is invalid (q/kv width not divisible by tp_size)");
        }

        sliding_rope_ = std::move(sliding_rope);
        global_rope_ = std::move(global_rope);
        if (is_sliding_) {
            if (!sliding_rope_ || sliding_rope_->head_dim() != head_dim_
                || sliding_rope_->rotary_dim() != head_dim_) {
                throw std::invalid_argument(
                    "gemma4_unified sliding layers require a full-dimension standard RoPE matching head_dim");
            }
        } else if (!global_rope_ || global_rope_->head_dim() != head_dim_) {
            throw std::invalid_argument(
                "gemma4_unified full layers require a ProportionalRoPE matching global_head_dim");
        }

        if (is_sliding_) {
            // P1-A：滑窗层 q/k/v 融合为一个 GEMM（QKVParallelLinear，主线 qwen3 同款机制）。
            // 融合权重按 checkpoint 原始键名 q_proj/k_proj/v_proj 拆分为视图注册（register_fn
            // 直接挂到本节点，不新增 "qkv_proj." 前缀）→ 权重树/键名校验与逐投影时完全一致。
            auto register_fn = [this](const std::string &name, infinilm::weights::Weight weight) {
                this->bind_weight(name, std::move(weight));
            };
            qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
                runtime, hidden_size, head_dim_, num_attention_heads_, num_key_value_heads_,
                "q_proj", "k_proj", "v_proj", register_fn,
                model_config->get_quantization_method(), /*bias=*/false, dtype, rank);
        } else {
            // 全局层无 v_proj（attention_k_eq_v），保持分立投影（仅 8 层，融合收益小）。
            q_proj_ = this->bind_child(
                "q_proj",
                std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                    runtime, hidden_size, q_dim, false, dtype, tp_rank, tp_size));
            k_proj_ = this->bind_child(
                "k_proj",
                std::make_shared<infinilm::layers::linear::ColumnParallelLinear>(
                    runtime, hidden_size, kv_dim, false, dtype, tp_rank, tp_size));
        }
        o_proj_ = this->bind_child(
            "o_proj",
            std::make_shared<infinilm::layers::linear::RowParallelLinear>(
                runtime, q_dim, hidden_size, false, dtype, tp_rank, tp_size, rank.comm));

        q_norm_ = this->bind_child(
            "q_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));
        k_norm_ = this->bind_child(
            "k_norm",
            std::make_shared<infinilm::layers::RMSNorm>(runtime, head_dim_, rms_norm_eps_, dtype));

        // HF 事实（v5.10.0 源码 433-445 行）：非 kv-shared 层**无论滑窗/全局**
        // 都对 value 做无权重 RMSNorm（v_norm with_scale=False）；全 1 权重为
        // 内部常量（不 bind、不参与 state_dict）。全局层 attention_k_eq_v 时
        // v 直接复用 k_proj 输出（K=V 语义）。
        if (!is_sliding_ && !model_config->get_or<bool>("attention_k_eq_v", false)) {
            throw std::invalid_argument(
                "gemma4_unified full_attention layers require attention_k_eq_v=true "
                "(checkpoint 全层无 v_proj 即依赖该语义)");
        }
        v_norm_ones_ = make_ones_1d(runtime, head_dim_, dtype);

        // S4：S3 时代为过判分把窗口暂关（window={-1,-1}）；现在滑窗层由模型内
        // forward_static_prefill_ 的加性 mask 实现（Fill+Tril 左窗，R8 关闭）。
        // 框架 AttentionLayer 只承担 decode（seq==1）与 KV cache 生命周期；
        // decode 的窗口限制见头文件"已知限制"。
        const std::vector<int64_t> window = std::vector<int64_t>{-1, -1};
        attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, head_dim_, /*scale=*/1.0f, num_key_value_heads_, layer_idx_,
            infinilm::runtime::Tensor(), infinilm::runtime::Tensor(),
            attention_backend, model_config->get_kv_quant_scheme(), window);

        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            try {
                runtime.syncStream();
            } catch (...) { std::terminate(); }
        }
        throw;
    }
}

infinilm::runtime::Tensor Gemma4Attention::forward(
    const infinilm::runtime::Tensor &positions,
    const infinilm::runtime::Tensor &hidden_states,
    infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    if (!attn_) {
        throw std::logic_error("gemma4_unified attention forward requires construction");
    }
    auto hidden = hidden_states;        // 线性层 forward 取非 const 引用
    const auto shape = hidden->shape(); // [batch, seq, hidden]
    if (shape.size() != 3) {
        throw std::invalid_argument("gemma4_unified attention expects hidden [batch, seq, hidden]");
    }
    const size_t batch = shape[0];
    const size_t seq_len = shape[1];

    infinilm::runtime::Tensor q;
    infinilm::runtime::Tensor k;
    infinilm::runtime::Tensor v;
    if (is_sliding_) {
        // P1-A：一次 GEMM 产出 q/k/v 的打包输出，跟随三个 narrow 视图（零拷贝；与 qwen3 相同）。
        const auto qkv_split = qkv_proj_->forward_split(runtime, hidden);
        q = std::get<0>(qkv_split); // [B, S, num_heads*head_dim]
        k = std::get<1>(qkv_split); // [B, S, kv*head_dim]
        v = std::get<2>(qkv_split); // [B, S, kv*head_dim]
    } else {
        q = q_proj_->forward(runtime, hidden); // [B, S, num_heads*head_dim]
        k = k_proj_->forward(runtime, hidden); // [B, S, kv*head_dim]
        // attention_k_eq_v：v 与 k 来自同一次 k_proj 输出（随后仅做无权重 v_norm，不旋转）。
        v = k;
    }

    // B2（预注册 2026-12-10）：decode 融合快速路径——q/k/v 三路 norm、q/k RoPE 与
    // KV cache 写入合并为单算子（数值语义与下方逐算子路径逐位对齐：fp32 归约、
    // 回舍 bf16、GPT_NEOX 半拆分配对、模型 dtype 角度表）。前置条件不满足返回空
    // 张量 → 回退原路径（含框架 AttentionLayer 回退）。
    infinilm::runtime::Tensor pos_for_rope = positions;
    const auto pos_shape = positions->shape();
    if (pos_shape.size() == 2) {
        pos_for_rope = positions->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        pos_for_rope = positions->contiguous(runtime)->view({1, pos_shape[0]});
    } else {
        throw std::runtime_error("gemma4_unified attention: unexpected position_ids shape");
    }
    if (seq_len == 1) {
        auto fused_output = forward_static_decode_fused_(
            runtime, q, k, v, pos_for_rope, forward_context);
        if (fused_output) {
            return o_proj_->forward(runtime, fused_output);
        }
    }

    auto q_normed = q_norm_->forward(runtime, q->view({batch * seq_len, num_attention_heads_, head_dim_}));
    auto k_normed = k_norm_->forward(runtime, k->view({batch * seq_len, num_key_value_heads_, head_dim_}));
    auto v_3d = v->view({batch * seq_len, num_key_value_heads_, head_dim_});
    // v_norm 适用于所有层（滑窗层 = v_proj 输出；全局层 = k_proj 输出，K=V）；无权重、不旋转。
    auto v_normed = scale_free_rmsnorm(runtime, v_3d, v_norm_ones_, static_cast<float>(rms_norm_eps_));

    auto q_4d = q_normed->view({batch, seq_len, num_attention_heads_, head_dim_});
    auto k_4d = k_normed->view({batch, seq_len, num_key_value_heads_, head_dim_});
    auto v_4d = v_normed->view({batch, seq_len, num_key_value_heads_, head_dim_});

    // 双制式 RoPE（就地）：滑窗=标准（θ=1e4 全维）；全局=proportional（θ=1e6，尾段恒等）。
    if (is_sliding_) {
        sliding_rope_->forward(runtime, q_4d, pos_for_rope, true);
        sliding_rope_->forward(runtime, k_4d, pos_for_rope, true);
    } else {
        global_rope_->forward(runtime, q_4d, pos_for_rope, true);
        global_rope_->forward(runtime, k_4d, pos_for_rope, true);
    }

    infinilm::runtime::Tensor attn_output;
    if (seq_len == 1) {
        // decode：P1-D 自定义路径（滑窗层 KV 截断到最近 window 个 token；与框架 generic
        // decode 逐算子同构，前置条件不满足时回退框架 AttentionLayer）。
        attn_output = forward_static_decode_(runtime, q_4d, k_4d, v_4d, forward_context);
    } else {
        // prefill：模型内自定义实现（因果 + 真滑窗 + 视觉块双向 mask，device 端构造）。
        attn_output = forward_static_prefill_(runtime, q_4d, k_4d, v_4d, forward_context);
    }
    return o_proj_->forward(runtime, attn_output);
}

infinilm::runtime::Tensor Gemma4Attention::forward_static_prefill_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_4d,
    const infinilm::runtime::Tensor &k_4d,
    const infinilm::runtime::Tensor &v_4d,
    infinilm::global_state::ForwardContext &forward_context) const {
    runtime.assertOwnerThread();
    if (attention_backend_ != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "gemma4_unified custom prefill requires the STATIC attention backend");
    }
    if (runtime.isGraphRecording()) {
        // 与 minicpmv 等既有先例一致：动态多模态/掩码元数据不参与图记录。
        throw std::invalid_argument(
            "gemma4_unified static prefill with additive mask is not recording-qualified; "
            "run this model with an eager Runtime");
    }

    const auto q_shape = q_4d->shape();
    if (q_shape.size() != 4 || q_shape[0] != 1) {
        throw std::invalid_argument(
            "gemma4_unified custom prefill supports batch=1 only "
            "(packed multi-request prefill falls back to per-request forwards)");
    }
    const size_t seq_len = q_shape[1];
    const size_t num_heads = q_shape[2];
    const size_t head_dim_q = q_shape[3];
    const size_t kv_heads = k_4d->size(2);
    const size_t value_head_dim = v_4d->size(3);

    // past/total/physical_row：优先用 rank_worker 预校验的 static_prefill_host 描述，
    // 否则退回 infer_engine 快照的 first_past/first_total（batch=1 时 physical_row=0）。
    const auto &attn_metadata = forward_context.attn_metadata;
    size_t past = 0;
    size_t total = 0;
    size_t physical_row = 0;
    bool use_physical_row = false;
    if (attn_metadata.static_prefill_host.has_value()) {
        const auto &prefill = *attn_metadata.static_prefill_host;
        if (prefill.batch_size != 1) {
            throw std::invalid_argument("gemma4_unified custom prefill supports batch=1 only");
        }
        past = prefill.past;
        total = prefill.total;
        physical_row = prefill.physical_row;
        use_physical_row = true;
    } else if (attn_metadata.first_past_sequence_length.has_value()
               && attn_metadata.first_total_sequence_length.has_value()) {
        past = *attn_metadata.first_past_sequence_length;
        total = *attn_metadata.first_total_sequence_length;
    } else {
        throw std::invalid_argument(
            "gemma4_unified custom prefill requires past/total sequence lengths metadata");
    }
    if (past + seq_len != total) {
        throw std::invalid_argument(
            "gemma4_unified custom prefill requires total == past + query length");
    }
    if (layer_idx_ >= forward_context.kv_cache_vec.size()
        || !forward_context.kv_cache_vec[layer_idx_]) {
        throw std::runtime_error("gemma4_unified custom prefill requires an allocated KV cache");
    }
    auto kv_cache = forward_context.kv_cache_vec[layer_idx_];
    if (kv_cache->ndim() != 5 || kv_cache->dtype() != q_4d->dtype()) {
        throw std::invalid_argument(
            "gemma4_unified custom prefill requires a 5D KV cache with the model dtype");
    }

    const auto device_type = runtime.device().type();
    auto cache_for_update = use_physical_row ? kv_cache->narrow({{1, physical_row, 1}}) : kv_cache;
    auto k_cache_layer = cache_for_update->narrow({{0, 0, 1}})->squeeze(0); // [1, kvH, L, D]
    auto v_cache_layer = cache_for_update->narrow({{0, 1, 1}})->squeeze(0);
    v_cache_layer = v_cache_layer->narrow({{3, 0, value_head_dim}});
    if (k_cache_layer->size(1) != kv_heads || k_cache_layer->size(3) != head_dim_q) {
        throw std::invalid_argument("gemma4_unified custom prefill KV cache geometry mismatch");
    }
    if (total > k_cache_layer->size(2)) {
        throw std::invalid_argument("gemma4_unified custom prefill exceeds the cache length");
    }

    // KV cache 写入（与框架 StaticAttentionImpl::do_kv_cache_update 相同做法）。
    auto k_permuted = k_4d->permute({0, 2, 1, 3}); // [1, kvH, S, D]
    auto v_permuted = v_4d->permute({0, 2, 1, 3});
    auto k_update = k_cache_layer->narrow({{2, past, seq_len}});
    auto v_update = v_cache_layer->narrow({{2, past, seq_len}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), k_permuted, false, k_update);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), v_permuted, false, v_update);

    // 注意力计算：与框架 StaticAttentionImpl 的 generic 路径逐算子同构。
    const size_t ngroup = num_heads / kv_heads;
    auto Q = q_4d->permute({0, 2, 1, 3})->contiguous(runtime)->view({kv_heads, ngroup * seq_len, head_dim_q});
    auto k_total = k_cache_layer->narrow({{2, 0, total}}); // [1, kvH, total, D]
    auto v_total = v_cache_layer->narrow({{2, 0, total}});
    auto K = k_total->view({kv_heads, total, head_dim_q});
    auto V = v_total->view({kv_heads, total, value_head_dim});
    auto K_transposed = K->permute({0, 2, 1}); // [kvH, D, total]

    auto attn_weight = Tensor::empty(runtime, {kv_heads, ngroup * seq_len, total}, q_4d->dtype());
    const auto selected = infini::ops::Gemm::DefaultConfig(device_type);
    infini::ops::GemmConfig gemm_config{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected.implementation_index());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, gemm_config,
        Q, K_transposed,
        std::optional<Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_weight);
    INFINILM_TRACE_OP(Gemm, attn_weight);

    auto attn_scores = attn_weight->view({num_heads, seq_len, total});
    // 注意（2026-12-03 实测教训）：此处**不能**像框架 generic 路径那样先 Tril(scores) 清零"未来"位置。
    // 纯因果时该步无害（未来反正被 -inf 掩掉），但视觉块内"未来"位置必须保留**真实分数**参与
    // 双向注意力；先清零会把 0 分喂进 softmax（块内填充值相同时数值不可见，S4-1 的 block 测试
    // 因此未暴露）。因果/窗口的可见性完全由下方的 -inf 加性 mask 决定，无需预先清零。

    // 加性 mask：Fill(-inf) → Triu(因果) [→ Tril(左窗)] → 视觉块置 0 → 加到 scores。
    auto mask = Tensor::empty(runtime, {seq_len, total}, attn_scores->dtype());
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Fill::DefaultConfig(device_type), mask,
        -std::numeric_limits<double>::infinity(), mask);
    infinilm::execution::submit<infini::ops::Triu>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Triu::DefaultConfig(device_type), mask,
        static_cast<int64_t>(total) - static_cast<int64_t>(seq_len) + 1, mask);
    if (is_sliding_) {
        if (sliding_window_ == 0) {
            throw std::invalid_argument("gemma4_unified sliding layer requires sliding_window > 0");
        }
        // HF sliding_window_overlay：可见 ⇔ kv_idx > q_idx - sliding_window。
        // 掩掉 j - i <= past - window 的位置（Tril 保留 j - i <= d）。
        auto lower = Tensor::empty(runtime, {seq_len, total}, attn_scores->dtype());
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Fill::DefaultConfig(device_type), lower,
            -std::numeric_limits<double>::infinity(), lower);
        infinilm::execution::submit<infini::ops::Tril>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Tril::DefaultConfig(device_type), lower,
            static_cast<int64_t>(past) - static_cast<int64_t>(sliding_window_), lower);
        infinilm::execution::submit<infini::ops::Add>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Add::DefaultConfig(device_type), mask, lower, mask);
    }
    const auto &visual_ranges = forward_context.mm_metadata.visual_token_ranges;
    if (visual_ranges.has_value() && !visual_ranges->empty()) {
        // 视觉块双向 mask（HF blockwise_overlay 等价构造）：块内对全部置 0（双向可见），
        // 并覆盖滑窗（HF 中块内注意力优先于窗口）。要求 past==0（提示词一次性 prefill）。
        if (past != 0) {
            throw std::invalid_argument(
                "gemma4_unified vision prefill requires an empty KV cache (past == 0)");
        }
        if (visual_ranges->size() % 2 != 0) {
            throw std::invalid_argument(
                "gemma4_unified visual_token_ranges must be [start, end) pairs");
        }
        for (size_t i = 0; i + 1 < visual_ranges->size(); i += 2) {
            const size_t start = (*visual_ranges)[i];
            const size_t end = (*visual_ranges)[i + 1];
            if (end < start || end > seq_len) {
                throw std::invalid_argument(
                    "gemma4_unified visual_token_ranges lie outside the query sequence");
            }
            zero_vision_block(runtime, mask, start, end - start);
        }
    }
    infinilm::execution::submit<infini::ops::Add>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Add::DefaultConfig(device_type), attn_scores, mask, attn_scores);
    INFINILM_TRACE_OP(Add, attn_scores);

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Softmax::DefaultConfig(device_type), attn_scores, int64_t{-1},
        std::optional<infini::ops::DataType>{}, attn_scores);

    // 注意（2026-12-03 实测教训）：第二个 GEMM 的 A 必须传 **attn_weight**（[kvH, ng*S, total]），
    // 不能传 attn_scores 视图（[H, S, total]）——两者虽是同一块内存，但批量 GEMM 按形状解释
    // 批次维度：传视图时 kv 组 1 的行会读到错位 5 行的注意力权重（kv 组 0 恰好不受影响），
    // 表现为"一半头正确、一半头错位"，S3 文本判分整体翻车。本行与框架 StaticAttentionImpl
    // generic 路径逐字一致，请勿"化简"。
    auto out = Tensor::empty(runtime, {kv_heads, ngroup * seq_len, value_head_dim}, q_4d->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, gemm_config,
        attn_weight, V,
        std::optional<Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);
    INFINILM_TRACE_OP(Gemm, out); // [kvH, ng*S, Dv]

    return out->view({1, num_heads, seq_len, value_head_dim})
        ->permute({0, 2, 1, 3})
        ->contiguous(runtime)
        ->view({1, seq_len, num_heads * value_head_dim});
}

infinilm::runtime::Tensor Gemma4Attention::forward_static_decode_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q_4d,
    const infinilm::runtime::Tensor &k_4d,
    const infinilm::runtime::Tensor &v_4d,
    infinilm::global_state::ForwardContext &forward_context) const {
    runtime.assertOwnerThread();
    if (attention_backend_ != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "gemma4_unified custom decode requires the STATIC attention backend");
    }
    if (runtime.isGraphRecording()) {
        // 与 prefill 同款防御：窗口起点来自宿主长度元数据，不可图记录。
        throw std::invalid_argument(
            "gemma4_unified static decode with window truncation is not recording-qualified; "
            "run this model with an eager Runtime");
    }

    // 前置条件不满足 → 回退框架 AttentionLayer（行为与 P1-D 之前完全一致）。
    auto framework_decode = [&]() {
        auto q_mut = q_4d;
        auto k_mut = k_4d;
        auto v_mut = v_4d;
        return attn_->forward(q_mut, k_mut, v_mut, forward_context);
    };

    const auto q_shape = q_4d->shape();
    if (q_shape.size() != 4 || q_shape[0] != 1 || q_shape[1] != 1) {
        return framework_decode();
    }
    const auto &attn_metadata = forward_context.attn_metadata;
    if (!attn_metadata.first_past_sequence_length.has_value()
        || !attn_metadata.first_total_sequence_length.has_value()) {
        return framework_decode();
    }
    if (attn_metadata.static_decode_host.has_value()
        && (!attn_metadata.static_decode_host->identity_rows
            || !attn_metadata.static_decode_host->uniform_lengths)) {
        return framework_decode();
    }
    if (layer_idx_ >= forward_context.kv_cache_vec.size()
        || !forward_context.kv_cache_vec[layer_idx_]) {
        return framework_decode();
    }
    auto kv_cache = forward_context.kv_cache_vec[layer_idx_];
    // 自定义路径要求单行物理 cache（服务端既定配置 static_cache_capacity=1）。
    if (kv_cache->ndim() != 5 || kv_cache->size(1) != 1 || kv_cache->dtype() != q_4d->dtype()) {
        return framework_decode();
    }
    const size_t past = *attn_metadata.first_past_sequence_length;
    const size_t total = *attn_metadata.first_total_sequence_length;
    if (total != past + 1) {
        return framework_decode();
    }
    const size_t num_heads = q_shape[2];
    const size_t head_dim_q = q_shape[3];
    const size_t kv_heads = k_4d->size(2);
    const size_t value_head_dim = v_4d->size(3);
    if (kv_heads == 0 || num_heads % kv_heads != 0 || k_4d->size(3) != head_dim_q) {
        return framework_decode();
    }

    const auto device_type = runtime.device().type();
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0); // [1, kvH, L, Dk]
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    v_cache_layer = v_cache_layer->narrow({{3, 0, value_head_dim}});
    if (k_cache_layer->size(0) != 1 || k_cache_layer->size(1) != kv_heads
        || k_cache_layer->size(3) != head_dim_q || total > k_cache_layer->size(2)
        || v_cache_layer->size(1) != kv_heads || v_cache_layer->size(3) != value_head_dim) {
        return framework_decode();
    }

    // 图编译器探测位：与框架 generic decode 一致，报告本路径不可图记录。
    if (attn_metadata.static_decode_recordable) {
        *attn_metadata.static_decode_recordable = false;
    }

    // KV cache 写入：与框架 do_kv_cache_update 相同做法（batch=1、物理行 0）。
    auto k_permuted = k_4d->permute({0, 2, 1, 3}); // [1, kvH, 1, D]
    auto v_permuted = v_4d->permute({0, 2, 1, 3});
    auto k_update = k_cache_layer->narrow({{2, past, 1}});
    auto v_update = v_cache_layer->narrow({{2, past, 1}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), k_permuted, false, k_update);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), v_permuted, false, v_update);

    // 可见范围：HF sliding_window_overlay 语义（可见 ⇔ kv_idx > q_idx - window）；
    // decode 的 query 位置为 past，故可见集 = [max(0, total - W), total)。
    // 全局层不截断。该公式与 prefill 的 Tril(d = past - W) 掩码公式一致（已数值验证）。
    size_t window_begin = 0;
    if (is_sliding_) {
        if (sliding_window_ == 0) {
            throw std::invalid_argument("gemma4_unified sliding layer requires sliding_window > 0");
        }
        if (total > sliding_window_) {
            window_begin = total - sliding_window_;
        }
    }
    const size_t kv_len = total - window_begin;

    // 注意力计算：与框架 StaticAttentionImpl 的 generic decode 逐算子同构
    // （total <= window 时与旧框架路径输出位级一致）。
    const size_t ngroup = num_heads / kv_heads;
    auto Q = q_4d->permute({0, 2, 1, 3})->contiguous(runtime)->view({kv_heads, ngroup, head_dim_q});
    auto K_win = k_cache_layer->narrow({{2, window_begin, kv_len}})->view({kv_heads, kv_len, head_dim_q});
    auto V_win = v_cache_layer->narrow({{2, window_begin, kv_len}})->view({kv_heads, kv_len, value_head_dim});
    auto K_transposed = K_win->permute({0, 2, 1}); // [kvH, D, kv_len]

    auto attn_weight = Tensor::empty(runtime, {kv_heads, ngroup, kv_len}, q_4d->dtype());
    const auto selected = infini::ops::Gemm::DefaultConfig(device_type);
    infini::ops::GemmConfig gemm_config{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected.implementation_index());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, gemm_config,
        Q, K_transposed,
        std::optional<Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_weight);
    INFINILM_TRACE_OP(Gemm, attn_weight);

    infinilm::execution::submit<infini::ops::Softmax>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::Softmax::DefaultConfig(device_type), attn_weight, int64_t{-1},
        std::optional<infini::ops::DataType>{}, attn_weight);

    // 教训同 prefill：第二个 GEMM 的 A 必须是 attn_weight 本体（batched GEMM 按形状解释批次维），
    // 不能换成等价内存的其他视图。
    auto out = Tensor::empty(runtime, {kv_heads, ngroup, value_head_dim}, q_4d->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, gemm_config,
        attn_weight, V_win,
        std::optional<Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);
    INFINILM_TRACE_OP(Gemm, out); // [kvH, ng, Dv]

    // B2.5（预注册 2026-12-10）：out 为 [kvH, ngroup, Dv] 行主序，平铺下标即
    // head-major 的 [H*Dv]（h = g*ngroup + m）；permute 仅交换 size=1 维，纯整形。
    // 直接视图返回，免一次连续化拷贝（等价性由 13 件套判分与 TRACE 复核）。
    return out->view({1, 1, num_heads * value_head_dim});
}

// B2（预注册 2026-12-10）：decode 融合快速路径。
// 数值语义与 forward() 中的逐算子路径（RmsNorm×3 → RotaryEmbedding×2 → KV Copy×2）
// 逐位对齐（fp32 归约/回舍/半拆分 RoPE/模型 dtype 角度表），由 InfiniOps 算子
// gemma_qkv_post 单 kernel 完成；q 输出天然连续（省去 Q 连续化 kernel）。
// 前置条件：与 forward_static_decode_ 相同；不满足返回空 Tensor 由调用方回退。
infinilm::runtime::Tensor Gemma4Attention::forward_static_decode_fused_(
    infinilm::runtime::Runtime &runtime,
    const infinilm::runtime::Tensor &q,
    const infinilm::runtime::Tensor &k,
    const infinilm::runtime::Tensor &v,
    const infinilm::runtime::Tensor &positions,
    infinilm::global_state::ForwardContext &forward_context) const {
    runtime.assertOwnerThread();
    if (attention_backend_ != ::infinilm::backends::AttentionBackend::STATIC_ATTN) {
        throw std::invalid_argument(
            "gemma4_unified custom decode requires the STATIC attention backend");
    }
    if (runtime.isGraphRecording()) {
        throw std::invalid_argument(
            "gemma4_unified static decode with window truncation is not recording-qualified; "
            "run this model with an eager Runtime");
    }

    const auto &attn_metadata = forward_context.attn_metadata;
    if (!attn_metadata.first_past_sequence_length.has_value()
        || !attn_metadata.first_total_sequence_length.has_value()) {
        return infinilm::runtime::Tensor();
    }
    if (attn_metadata.static_decode_host.has_value()
        && (!attn_metadata.static_decode_host->identity_rows
            || !attn_metadata.static_decode_host->uniform_lengths)) {
        return infinilm::runtime::Tensor();
    }
    if (layer_idx_ >= forward_context.kv_cache_vec.size()
        || !forward_context.kv_cache_vec[layer_idx_]) {
        return infinilm::runtime::Tensor();
    }
    auto kv_cache = forward_context.kv_cache_vec[layer_idx_];
    if (kv_cache->ndim() != 5 || kv_cache->size(1) != 1 || kv_cache->dtype() != q->dtype()) {
        return infinilm::runtime::Tensor();
    }
    const size_t past = *attn_metadata.first_past_sequence_length;
    const size_t total = *attn_metadata.first_total_sequence_length;
    if (total != past + 1) {
        return infinilm::runtime::Tensor();
    }
    const size_t num_heads = num_attention_heads_;
    const size_t head_dim_q = head_dim_;
    const size_t kv_heads = num_key_value_heads_;
    const size_t value_head_dim = head_dim_;
    if (kv_heads == 0 || num_heads % kv_heads != 0) {
        return infinilm::runtime::Tensor();
    }

    const auto device_type = runtime.device().type();
    auto k_cache_layer = kv_cache->narrow({{0, 0, 1}})->squeeze(0); // [1, kvH, L, Dk]
    auto v_cache_layer = kv_cache->narrow({{0, 1, 1}})->squeeze(0);
    v_cache_layer = v_cache_layer->narrow({{3, 0, value_head_dim}});
    if (k_cache_layer->size(0) != 1 || k_cache_layer->size(1) != kv_heads
        || k_cache_layer->size(3) != head_dim_q || total > k_cache_layer->size(2)
        || v_cache_layer->size(1) != kv_heads || v_cache_layer->size(3) != value_head_dim) {
        return infinilm::runtime::Tensor();
    }
    if (attn_metadata.static_decode_recordable) {
        *attn_metadata.static_decode_recordable = false;
    }

    // ---- 融合 post-op：q/k/v norm + q/k rope + KV 行写入（单 kernel） ----
    auto q2d = q->view({num_heads, head_dim_q}); // [H, D]（qkv 投影输出的头部自然连续）
    auto k2d = k->view({kv_heads, head_dim_q});  // [K, D]
    auto v2d = v->view({kv_heads, value_head_dim});
    auto q_out = Tensor::empty(runtime, {num_heads, head_dim_q}, q->dtype());
    auto k_dst = k_cache_layer->narrow({{2, past, 1}}); // [1, K, 1, D]
    auto v_dst = v_cache_layer->narrow({{2, past, 1}});
    Tensor cos_t;
    Tensor sin_t;
    if (is_sliding_) {
        cos_t = sliding_rope_->cos_cache();
        sin_t = sliding_rope_->sin_cache();
    } else {
        cos_t = global_rope_->cos_view();
        sin_t = global_rope_->sin_view();
    }
    infinilm::execution::submit<infini::ops::GemmaQkvPost>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        infini::ops::GemmaQkvPost::DefaultConfig(device_type),
        q2d, k2d, v2d, q_norm_->weight(), k_norm_->weight(),
        cos_t, sin_t, positions, k_dst, v_dst,
        static_cast<float>(rms_norm_eps_), q_out);
    INFINILM_TRACE_OP(GemmaQkvPost, q_out);

    // ---- 以下与 forward_static_decode_ 的注意力 core 逐算子同构 ----
    size_t window_begin = 0;
    if (is_sliding_) {
        if (sliding_window_ == 0) {
            throw std::invalid_argument("gemma4_unified sliding layer requires sliding_window > 0");
        }
        if (total > sliding_window_) {
            window_begin = total - sliding_window_;
        }
    }
    const size_t kv_len = total - window_begin;
    const size_t ngroup = num_heads / kv_heads;
    auto Q = q_out->view({kv_heads, ngroup, head_dim_q});
    auto K_win = k_cache_layer->narrow({{2, window_begin, kv_len}})->view({kv_heads, kv_len, head_dim_q});
    auto V_win = v_cache_layer->narrow({{2, window_begin, kv_len}})->view({kv_heads, kv_len, value_head_dim});
    auto K_transposed = K_win->permute({0, 2, 1}); // [kvH, D, kv_len]

    auto attn_weight = Tensor::empty(runtime, {kv_heads, ngroup, kv_len}, q->dtype());
    const auto selected = infini::ops::Gemm::DefaultConfig(device_type);
    infini::ops::GemmConfig gemm_config{infini::ops::GemmConfig::Fp32Precision::DefaultFast};
    gemm_config.set_implementation_index(selected.implementation_index());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, gemm_config,
        Q, K_transposed,
        std::optional<Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, attn_weight);
    INFINILM_TRACE_OP(Gemm, attn_weight);

    // T2a（预注册 2026-12-11）：Softmax+GEMM2 合一（decode 2 发射 -> 1）。
    // 数值语义与被替换的两发射逐边界对齐：e_j 回舍 T 后除法（同 Softmax 的
    // kernel 边界），GEMV fp32 累加一次回舍（同第二个 GEMM）。几何前置不满足
    // 时回退原两发射路径。
    auto out = Tensor::empty(runtime, {kv_heads, ngroup, value_head_dim}, q->dtype());
    const int64_t softmax_gemv_vec = is_sliding_ ? 1 : 2;
    const auto softmax_gemv_dtype = q->dtype();
    const bool softmax_gemv_ok = device_type != Device::Type::kCpu
                              && (softmax_gemv_dtype == DataType::kBFloat16
                                  || softmax_gemv_dtype == DataType::kFloat16
                                  || softmax_gemv_dtype == DataType::kFloat32)
                              && value_head_dim % static_cast<size_t>(softmax_gemv_vec) == 0
                              && kv_len >= 1
                              && kv_len <= infini::ops::GemmaSoftmaxGemv::kMaxKvLen;
    if (softmax_gemv_ok) {
        infinilm::execution::submit<infini::ops::GemmaSoftmaxGemv>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::GemmaSoftmaxGemv::DefaultConfig(device_type),
            attn_weight->view({num_heads, kv_len}), V_win, softmax_gemv_vec,
            out->view({num_heads, value_head_dim}));
        INFINILM_TRACE_OP(GemmaSoftmaxGemv, out);
    } else {
        infinilm::execution::submit<infini::ops::Softmax>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::Softmax::DefaultConfig(device_type), attn_weight,
            int64_t{-1}, std::optional<infini::ops::DataType>{}, attn_weight);
        infinilm::execution::submit<infini::ops::Gemm>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            gemm_config, attn_weight, V_win, std::optional<Tensor>{},
            std::optional<float>{1.0F}, std::optional<float>{0.0F},
            std::optional<int>{}, std::optional<int>{}, out);
        INFINILM_TRACE_OP(Gemm, out);
    }

    // B2.5（预注册 2026-12-10）：out 为 [kvH, ngroup, Dv] 行主序，平铺下标即
    // head-major 的 [H*Dv]（h = g*ngroup + m）；permute 仅交换 size=1 维，纯整形。
    // 直接视图返回，免一次连续化拷贝（等价性由 13 件套判分与 TRACE 复核）。
    return out->view({1, 1, num_heads * value_head_dim});
}

} // namespace infinilm::models::gemma4_unified
