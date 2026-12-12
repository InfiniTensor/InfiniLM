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
#include "gemma4_unified_fused_ops.hpp"
#include "gemma4_unified_rope.hpp"

namespace infinilm::models::gemma4_unified {

namespace {

using infinilm::runtime::DataType;
using infinilm::runtime::Device;
using infinilm::runtime::Runtime;
using infinilm::runtime::Tensor;

// Weight-free RMSNorm (HF with_scale=False): reuses the RmsNorm op with an
// all-ones weight. The weight tensor is an internal constant (not bound and
// not part of state_dict/load validation).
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

// Zero the whole [start, start+span) square of the additive mask (bidirectional
// visibility inside the vision block).
// Built on device: Fill(0) into a small constant block -> Copy into the mask
// sub-view (the same approach as the framework KV-cache sub-view Copy).
// Vision-block prefill only allows past==0 (one-shot prompt prefill), so the
// query-row and key-column indices coincide as [start, end).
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
    (void)ep_config; // no MoE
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

        // Layer-type-driven dimension resolution (config-driven; tiny and 12B
        // share the same path):
        //   sliding: head_dim + num_key_value_heads + fused qkv projection
        //            (P1-A) + standard RoPE
        //   full:    global_head_dim + num_global_key_value_heads, no v_proj
        //            (attention_k_eq_v)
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
            // The checkpoint (measured on tiny) has no q/k/v/o bias; 12B is
            // expected to be the same. If a bias-carrying gemma4 variant ever
            // appears, this fails explicitly instead of silently skipping
            // weights.
            throw std::invalid_argument(
                "gemma4_unified checkpoints carry no attention bias; attention_bias=true is unsupported");
        }
        const size_t tp_rank = static_cast<size_t>(rank.tp_rank);
        const size_t tp_size = static_cast<size_t>(rank.tp_size);
        if (tp_size > 1) {
            // The KV=1 head replication semantics of global layers would need
            // QKVParallelLinear-style load-time sharding (hardening item DR-9);
            // this is currently rejected explicitly instead of silently
            // mismatching.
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
            // P1-A: sliding layers fuse q/k/v into one GEMM
            // (QKVParallelLinear, the same mechanism as mainline qwen3).
            // The fused weight is registered as split views under the original
            // checkpoint keys q_proj/k_proj/v_proj (register_fn binds directly
            // on this node, no new "qkv_proj." prefix), so the weight tree and
            // key checks are identical to the per-projection layout.
            auto register_fn = [this](const std::string &name, infinilm::weights::Weight weight) {
                this->bind_weight(name, std::move(weight));
            };
            qkv_proj_ = std::make_shared<infinilm::layers::linear::QKVParallelLinear>(
                runtime, hidden_size, head_dim_, num_attention_heads_, num_key_value_heads_,
                "q_proj", "k_proj", "v_proj", register_fn,
                model_config->get_quantization_method(), /*bias=*/false, dtype, rank);
        } else {
            // Global layers have no v_proj (attention_k_eq_v) and keep
            // separate projections (only 8 layers, small fusion benefit).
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

        // HF fact (v5.10.0 source lines 433-445): non-kv-shared layers,
        // whether sliding or global, apply a weight-free RMSNorm to the value
        // (v_norm with_scale=False); the all-ones weight is an internal
        // constant (not bound, not part of state_dict). For global layers with
        // attention_k_eq_v, v directly reuses the k_proj output (K=V
        // semantics).
        if (!is_sliding_ && !model_config->get_or<bool>("attention_k_eq_v", false)) {
            throw std::invalid_argument(
                "gemma4_unified full_attention layers require attention_k_eq_v=true "
                "(the checkpoint has no v_proj on any layer, so it depends on "
                "this semantic)");
        }
        v_norm_ones_ = make_ones_1d(runtime, head_dim_, dtype);

        // S4: in the S3 era the window was temporarily disabled to pass
        // scoring (window={-1,-1}); sliding layers now implement the window
        // through the additive mask of forward_static_prefill_ (Fill+Tril left
        // window, R8 closed). The framework AttentionLayer only carries the
        // decode (seq==1) fallback and the KV-cache lifecycle; decode window
        // limits are documented under "limits" in the header.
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
    auto hidden = hidden_states;        // linear forward takes a non-const ref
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
        // P1-A: one GEMM produces the packed q/k/v output, followed by three
        // narrow views (zero copy; same as qwen3).
        const auto qkv_split = qkv_proj_->forward_split(runtime, hidden);
        q = std::get<0>(qkv_split); // [B, S, num_heads*head_dim]
        k = std::get<1>(qkv_split); // [B, S, kv*head_dim]
        v = std::get<2>(qkv_split); // [B, S, kv*head_dim]
    } else {
        q = q_proj_->forward(runtime, hidden); // [B, S, num_heads*head_dim]
        k = k_proj_->forward(runtime, hidden); // [B, S, kv*head_dim]
        // attention_k_eq_v: v comes from the same k_proj output as k
        // (afterwards only the weight-free v_norm is applied; no rotation).
        v = k;
    }

    // B2 (pre-registered 2026-12-10): fused decode fast path - the three
    // q/k/v norms, q/k RoPE and the KV-cache writes are merged into a single
    // op (numerics bit-aligned with the per-op path below: fp32 reductions,
    // bf16 round-back, GPT_NEOX half-split pairing, model-dtype angle
    // tables). Unmet preconditions return an empty tensor -> the original
    // path (including the framework AttentionLayer fallback).
    infinilm::runtime::Tensor pos_for_rope = positions;
    const auto pos_shape = positions->shape();
    if (pos_shape.size() == 2) {
        pos_for_rope = positions->contiguous(runtime);
    } else if (pos_shape.size() == 1) {
        pos_for_rope = positions->contiguous(runtime)->view({1, pos_shape[0]});
    } else {
        throw std::runtime_error("gemma4_unified attention: unexpected position_ids shape");
    }
#if defined(INFINI_OPS_HAS_GEMMA_QKV_POST) && defined(INFINI_OPS_HAS_GEMMA_SOFTMAX_GEMV)
    if (seq_len == 1 && gemma_fused_ops_enabled(runtime)) {
        auto fused_output = forward_static_decode_fused_(
            runtime, q, k, v, pos_for_rope, forward_context);
        if (fused_output) {
            return o_proj_->forward(runtime, fused_output);
        }
    }
#endif

    auto q_normed = q_norm_->forward(runtime, q->view({batch * seq_len, num_attention_heads_, head_dim_}));
    auto k_normed = k_norm_->forward(runtime, k->view({batch * seq_len, num_key_value_heads_, head_dim_}));
    auto v_3d = v->view({batch * seq_len, num_key_value_heads_, head_dim_});
    // v_norm applies to all layers (sliding layers: the v_proj output;
    // global layers: the k_proj output, K=V); weight-free and not rotated.
    auto v_normed = scale_free_rmsnorm(runtime, v_3d, v_norm_ones_, static_cast<float>(rms_norm_eps_));

    auto q_4d = q_normed->view({batch, seq_len, num_attention_heads_, head_dim_});
    auto k_4d = k_normed->view({batch, seq_len, num_key_value_heads_, head_dim_});
    auto v_4d = v_normed->view({batch, seq_len, num_key_value_heads_, head_dim_});

    // Dual-variant RoPE (in place): sliding=standard (theta=1e4 full width);
    // global=proportional (theta=1e6, identity tail).
    if (is_sliding_) {
        sliding_rope_->forward(runtime, q_4d, pos_for_rope, true);
        sliding_rope_->forward(runtime, k_4d, pos_for_rope, true);
    } else {
        global_rope_->forward(runtime, q_4d, pos_for_rope, true);
        global_rope_->forward(runtime, k_4d, pos_for_rope, true);
    }

    infinilm::runtime::Tensor attn_output;
    if (seq_len == 1) {
        // decode: the P1-D custom path (sliding layers truncate the KV read
        // to the latest window tokens; isomorphic to the framework generic
        // decode op by op, falling back to the framework AttentionLayer when
        // preconditions fail).
        attn_output = forward_static_decode_(runtime, q_4d, k_4d, v_4d, forward_context);
    } else {
        // prefill: the in-model implementation (causal + true sliding window
        // + vision-block bidirectional mask, built on device).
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
        // Same as the existing minicpmv precedent: dynamic multimodal/mask
        // metadata does not participate in graph recording.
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

    // past/total/physical_row: prefer the static_prefill_host description
    // pre-validated by rank_worker, otherwise fall back to the first_past/
    // first_total snapshot from infer_engine (physical_row=0 when batch=1).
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

    // KV cache write (the same approach as framework
    // StaticAttentionImpl::do_kv_cache_update).
    auto k_permuted = k_4d->permute({0, 2, 1, 3}); // [1, kvH, S, D]
    auto v_permuted = v_4d->permute({0, 2, 1, 3});
    auto k_update = k_cache_layer->narrow({{2, past, seq_len}});
    auto v_update = v_cache_layer->narrow({{2, past, seq_len}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), k_permuted, false, k_update);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), v_permuted, false, v_update);

    // Attention computation: isomorphic op by op to the framework
    // StaticAttentionImpl generic path.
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
    // Note (measured lesson, 2026-12-03): this must NOT pre-zero "future"
    // positions with Tril(scores) like the framework generic path does.
    // Under pure causality that step is harmless (the future is masked by
    // -inf anyway), but inside vision blocks the "future" positions must keep
    // their real scores for bidirectional attention; pre-zeroing would feed
    // 0 scores into the softmax (invisible when block fill values coincide,
    // which is why the S4-1 block test did not catch it). Causality/window
    // visibility is fully decided by the -inf additive mask below; no
    // pre-zeroing is needed.

    // Additive mask: Fill(-inf) -> Triu(causal) [-> Tril(left window)] ->
    // zero vision blocks -> add to scores.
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
        // HF sliding_window_overlay: visible iff kv_idx > q_idx -
        // sliding_window. Mask the positions with j - i <= past - window
        // (Tril keeps j - i <= d).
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
        // Vision-block bidirectional mask (the HF blockwise_overlay
        // equivalent): zero the whole block (bidirectional visibility); it
        // overrides the sliding window (block attention takes precedence over
        // the window in HF). Requires past==0 (one-shot prompt prefill).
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

    // Note (measured lesson, 2026-12-03): the second GEMM must receive
    // **attn_weight** ([kvH, ng*S, total]) as A, not the attn_scores view
    // ([H, S, total]) - both alias the same memory, but a batched GEMM
    // interprets the batch dimension from the shape: with the view, rows of
    // kv group 1 read attention weights shifted by 5 rows (group 0 happens to
    // be unaffected), showing up as "half the heads correct, half
    // misaligned" and flipping the whole S3 text scoring. This line is
    // verbatim-identical to the framework StaticAttentionImpl generic path;
    // do not "simplify" it.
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
        // Same defense as prefill: the window start comes from host length
        // metadata, so this is not graph-recordable.
        throw std::invalid_argument(
            "gemma4_unified static decode with window truncation is not recording-qualified; "
            "run this model with an eager Runtime");
    }

    // Unmet preconditions -> fall back to the framework AttentionLayer
    // (behavior exactly as before P1-D).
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
    // The custom path requires a single-row physical cache (the fixed server
    // configuration static_cache_capacity=1).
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

    // Graph-compiler probe bit: same as the framework generic decode, this
    // path reports itself as not graph-recordable.
    if (attn_metadata.static_decode_recordable) {
        *attn_metadata.static_decode_recordable = false;
    }

    // KV cache write: same approach as framework do_kv_cache_update
    // (batch=1, physical row 0).
    auto k_permuted = k_4d->permute({0, 2, 1, 3}); // [1, kvH, 1, D]
    auto v_permuted = v_4d->permute({0, 2, 1, 3});
    auto k_update = k_cache_layer->narrow({{2, past, 1}});
    auto v_update = v_cache_layer->narrow({{2, past, 1}});
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), k_permuted, false, k_update);
    infinilm::execution::submit<infini::ops::Copy>(
        runtime, infini::ops::Copy::DefaultConfig(device_type), v_permuted, false, v_update);

    // Visible range: HF sliding_window_overlay semantics (visible iff
    // kv_idx > q_idx - window); the decode query position is past, so the
    // visible set is [max(0, total - W), total). Global layers do not
    // truncate. This formula matches the prefill Tril(d = past - W) mask
    // formula (verified numerically).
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

    // Attention computation: isomorphic op by op to the framework
    // StaticAttentionImpl generic decode (bit-identical to the old framework
    // path when total <= window).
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

    // Same lesson as prefill: the second GEMM's A must be the attn_weight
    // object itself (batched GEMM interprets the batch dimension from the
    // shape); never substitute an equivalent-memory view.
    auto out = Tensor::empty(runtime, {kv_heads, ngroup, value_head_dim}, q_4d->dtype());
    infinilm::execution::submit<infini::ops::Gemm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly, gemm_config,
        attn_weight, V_win,
        std::optional<Tensor>{}, std::optional<float>{1.0F},
        std::optional<float>{0.0F}, std::optional<int>{}, std::optional<int>{}, out);
    INFINILM_TRACE_OP(Gemm, out); // [kvH, ng, Dv]

    // B2.5 (pre-registered 2026-12-10): out is [kvH, ngroup, Dv] row-major;
    // flattened it is exactly head-major [H*Dv] (h = g*ngroup + m); the
    // permute only swaps size-1 dims, i.e. pure reshaping. Returning the view
    // directly avoids one contiguous copy (equivalence re-checked by the
    // 13-test suite and TRACE).
    return out->view({1, 1, num_heads * value_head_dim});
}

// B2 (pre-registered 2026-12-10): fused decode fast path.
// Numerics are bit-aligned with the per-op path in forward() (RmsNorm x3 ->
// RotaryEmbedding x2 -> KV Copy x2; fp32 reductions/round-back/half-split
// RoPE/model-dtype angle tables), done by the single-kernel InfiniOps op
// gemma_qkv_post; the q output is naturally contiguous (the Q contiguous
// kernel is saved). Preconditions: same as forward_static_decode_; when
// unmet, an empty Tensor is returned and the caller falls back.
#if defined(INFINI_OPS_HAS_GEMMA_QKV_POST) && defined(INFINI_OPS_HAS_GEMMA_SOFTMAX_GEMV)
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

    // ---- fused post-op: q/k/v norm + q/k rope + KV row writes (one kernel) ----
    auto q2d = q->view({num_heads, head_dim_q}); // [H, D] (heads are naturally
                                                 // contiguous in the qkv output)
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

    // ---- below: isomorphic op by op to the attention core of
    // forward_static_decode_ ----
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

    // T2a (pre-registered 2026-12-11): Softmax+GEMM2 fused (decode 2 launches
    // -> 1). Numerics align boundary by boundary with the replaced two-launch
    // sequence: e_j is rounded to T before the division (the Softmax kernel
    // boundary), and the GEMV accumulates in fp32 with one round-back (the
    // second GEMM). Falls back to the original two launches when geometry
    // preconditions fail.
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

    // B2.5 (pre-registered 2026-12-10): out is [kvH, ngroup, Dv] row-major;
    // flattened it is exactly head-major [H*Dv] (h = g*ngroup + m); the
    // permute only swaps size-1 dims, i.e. pure reshaping. Returning the view
    // directly avoids one contiguous copy (equivalence re-checked by the
    // 13-test suite and TRACE).
    return out->view({1, 1, num_heads * value_head_dim});
}
#endif

} // namespace infinilm::models::gemma4_unified
