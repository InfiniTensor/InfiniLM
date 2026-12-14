#include "glm_attention.hpp"
#include "../../execution/paged_cache_checks.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../layers/attention/attention_checks.hpp"
#include "../../weights/weights.hpp"
#include "glm_debug_dump.hpp"
#include "runtime/runtime.hpp"
#include "runtime/utils.hpp"
#include <algorithm>
#include <base/bmm.h>
#include <base/gemm.h>
#include <base/matmul.h>
#include <base/reshape_and_cache_flash.h>
#include <exception>
#include <limits>

#include "../../layers/attention/attention.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "../../utils.hpp"
#include "../deepseek_v2/deepseek_v2_utils.hpp"
#include <base/concat_mla_q.h>
#include <base/flash_attn_varlen_func.h>
#include <base/flash_attn_with_kvcache.h>
#include <base/fp8_mla_rmsnorm_cache.h>
#include <base/fp8_sparse_mla.h>
#include <base/map_decode_request_block_indices.h>
#include <base/paged_attention_mla.h>
#include <base/sparse_flash_mla.h>
#include <base/topk_indices_context_lens.h>

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <tuple>

namespace infinilm::models::glm_moe_dsa {

GlmMLAAttention::GlmMLAAttention(infinilm::runtime::Runtime &runtime,
                                 std::shared_ptr<infinilm::config::ModelConfig> model_config,
                                 size_t layer_idx,
                                 const engine::distributed::RankInfo &rank_info,
                                 backends::AttentionBackend attention_backend) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("GlmMLAAttention construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Deepseek construction resources");
    }
    if (attention_backend != backends::AttentionBackend::STATIC_ATTN
        && attention_backend != backends::AttentionBackend::PAGED_ATTN
        && attention_backend != backends::AttentionBackend::FLASH_ATTN) {
        throw std::invalid_argument("Unsupported explicit Deepseek attention backend");
    }
    try {
        layer_idx_ = layer_idx;
        hidden_size_ = model_config->get<size_t>("hidden_size");
        qk_nope_head_dim_ = model_config->get<size_t>("qk_nope_head_dim");
        qk_rope_head_dim_ = model_config->get<size_t>("qk_rope_head_dim");
        q_head_dim_ = qk_nope_head_dim_ + qk_rope_head_dim_;
        v_head_dim_ = model_config->get<size_t>("v_head_dim");
        kv_lora_rank_ = model_config->get<size_t>("kv_lora_rank");
        mla_head_dim_ = kv_lora_rank_ + qk_rope_head_dim_;

        q_lora_rank_ = model_config->get<size_t>("q_lora_rank");
        if (q_lora_rank_ == 0) {
            throw std::runtime_error("GlmMLAAttention requires a positive q_lora_rank");
        }

        const auto &dtype{model_config->get_dtype()};
        const size_t total_num_heads = model_config->get<size_t>("num_attention_heads");
        const bool attention_bias = model_config->get_or<bool>("attention_bias", false);
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");

        const int tp_rank = rank_info.tp_rank;
        const int tp_size = rank_info.tp_size;
        tp_size_ = static_cast<size_t>(tp_size);
        if ((total_num_heads < static_cast<size_t>(tp_size)) || (total_num_heads % static_cast<size_t>(tp_size) != 0)) {
            throw std::runtime_error("GlmMLAAttention: num_attention_heads must be divisible by tp_size");
        }
        num_attention_heads_ = total_num_heads / static_cast<size_t>(tp_size);
        attention_backend_ = attention_backend;

        auto quantization_method = model_config->get_quantization_method();
        if (!attention_bias) {
            fused_qkv_a_proj_ = std::make_shared<infinilm::layers::linear::MergedReplicatedLinear>(
                runtime,
                hidden_size_,
                std::vector<size_t>{q_lora_rank_, kv_lora_rank_ + qk_rope_head_dim_},
                std::vector<std::string>{"q_a_proj", "kv_a_proj_with_mqa"},
                [this](const std::string &name, infinilm::weights::Weight weight) {
                    this->bind_weight(name, std::move(weight));
                },
                quantization_method,
                false,
                dtype);
        } else {
            q_a_proj_ = this->bind_child("q_a_proj", std::make_shared<std::remove_reference_t<decltype(*q_a_proj_)>>(runtime, hidden_size_, q_lora_rank_, quantization_method, false, dtype));
            kv_a_proj_with_mqa_ = this->bind_child("kv_a_proj_with_mqa", std::make_shared<std::remove_reference_t<decltype(*kv_a_proj_with_mqa_)>>(runtime, hidden_size_, kv_lora_rank_ + qk_rope_head_dim_, quantization_method, attention_bias, dtype));
        }
        q_a_layernorm_ = this->bind_child("q_a_layernorm", std::make_shared<std::remove_reference_t<decltype(*q_a_layernorm_)>>(runtime, q_lora_rank_, rms_norm_eps, dtype));
        q_b_proj_ = this->bind_child("q_b_proj", std::make_shared<std::remove_reference_t<decltype(*q_b_proj_)>>(runtime, q_lora_rank_, total_num_heads * q_head_dim_, quantization_method, false, dtype, tp_rank, tp_size));
        kv_a_layernorm_ = this->bind_child("kv_a_layernorm", std::make_shared<std::remove_reference_t<decltype(*kv_a_layernorm_)>>(runtime, kv_lora_rank_, rms_norm_eps, dtype));
        kv_b_proj_ = this->bind_child("kv_b_proj", std::make_shared<std::remove_reference_t<decltype(*kv_b_proj_)>>(runtime, kv_lora_rank_, total_num_heads * (qk_nope_head_dim_ + v_head_dim_), quantization_method, false, dtype, tp_rank, tp_size));
        o_proj_ = this->bind_child("o_proj", std::make_shared<std::remove_reference_t<decltype(*o_proj_)>>(runtime, total_num_heads * v_head_dim_, hidden_size_, quantization_method, attention_bias, dtype, tp_rank, tp_size, rank_info.comm));

        rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(runtime, model_config, runtime.device());
        softmax_scale_ = models::deepseek_v2::deepseek_v2_attention_softmax_scale(model_config, static_cast<float>(q_head_dim_));

        infinilm::layers::attention::init_kv_cache_quant_params(
            runtime, [this](const std::string &n, infinilm::weights::Weight p) { this->bind_weight(n, std::move(p)); }, kv_cache_k_scale_, kv_cache_v_scale_, model_config->get_kv_quant_scheme());
        latent_attn_ = std::make_shared<infinilm::layers::attention::AttentionLayer>(
            num_attention_heads_, mla_head_dim_, softmax_scale_, 1, layer_idx_,
            kv_cache_k_scale_, kv_cache_v_scale_, attention_backend_,
            model_config->get_kv_quant_scheme());
        const auto &config_json = model_config->get_config_json();
        use_sparse_ = config_json.contains("index_topk");
        if (use_sparse_) {
            if (attention_backend_ == backends::AttentionBackend::STATIC_ATTN) {
                throw std::invalid_argument("GlmMLAAttention: DSA requires paged attention");
            }
            const auto indexer_types = config_json.value("indexer_types", nlohmann::json::array());
            if (layer_idx < indexer_types.size()) {
                skip_topk_ = indexer_types.at(layer_idx).get<std::string>() == "shared";
            }
            if (!skip_topk_) {
                indexer_ = this->bind_child("indexer", std::make_shared<GlmIndexer>(
                                                           runtime, model_config, layer_idx, rank_info));
            }
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor GlmMLAAttention::position_ids_for_rope_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &position_ids) const {
    auto pos_shape = position_ids->shape();
    if (pos_shape.size() == 2) {
        return position_ids->narrow({{0, 0, 1}})->contiguous(runtime)->view({pos_shape[1]});
    }
    if (pos_shape.size() == 1) {
        return position_ids->is_contiguous() ? position_ids : position_ids->contiguous(runtime);
    }
    throw std::runtime_error("GlmMLAAttention: unexpected position_ids shape");
}

void GlmMLAAttention::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    dequantize_kv_b_(runtime);
}

void GlmMLAAttention::dequantize_kv_b_(infinilm::runtime::Runtime &runtime) const {
    // The per-head MLA projections need the kv_b matrix as plain dtype; the
    // GLM checkpoint stores it as int8 + per-out-channel fp32 scale. Dequantize
    // once on the host (the Iluvatar native Cast covers float types only).
    auto weight = kv_b_proj_->get_parameter_ref("weight").tensor();
    if (!weight || weight->ndim() != 2) {
        throw std::runtime_error("GlmMLAAttention: kv_b weight is not a 2D tensor");
    }
    // ColumnParallelLinear reports the model-level output width; use the actual
    // sharded weight extent so TP>1 dequantization stays in bounds. The dense
    // W8A8 runtime layout is row-major [in, out] (vLLM/cuinfer), but tolerate the
    // checkpoint [out, in] layout too so this hook is independent of traversal order.
    const auto &quant = kv_b_proj_->get_quantization();
    const bool none_quant = !quant || quant->get_quant_scheme() == infinilm::quantization::QuantScheme::NONE;
    auto scale = none_quant ? infinilm::runtime::Tensor{} : kv_b_proj_->get_parameter_ref("weight_scale").tensor();
    const size_t out_features = none_quant ? weight->size(0)
                                           : (weight->size(0) == scale->size(0) ? weight->size(0) : weight->size(1));
    const size_t kv_lora = weight->size(0) == out_features ? weight->size(1) : weight->size(0);
    if (kv_lora != kv_lora_rank_
        || out_features != num_attention_heads_ * (qk_nope_head_dim_ + v_head_dim_)) {
        throw std::runtime_error("GlmMLAAttention: kv_b weight shape does not match the absorbed MLA geometry");
    }
    const bool runtime_layout = weight->size(0) == kv_lora && weight->size(1) == out_features;
    if (std::getenv("INFINILM_GLM_LAYER_DUMP") != nullptr) {
        std::fprintf(stderr, "[kvb] layer=%zu weight=[%zu,%zu] runtime_layout=%d\n", layer_idx_, weight->size(0),
                     weight->size(1), static_cast<int>(runtime_layout));
    }
    if (none_quant) {
        auto out_in = runtime_layout ? weight->permute({1, 0}) : weight;
        kv_b_dequant_ = out_in->view({num_attention_heads_, qk_nope_head_dim_ + v_head_dim_, kv_lora})->contiguous(runtime);
        return;
    }
    if (weight->dtype() != infinilm::runtime::DataType::kInt8 || scale->dtype() != infinilm::runtime::DataType::kFloat32) {
        throw std::runtime_error("GlmMLAAttention: unsupported kv_b quantization for dequantization");
    }
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto w_cpu = runtime_layout ? weight->permute({1, 0})->contiguous(runtime)->to(runtime, cpu) : weight->to(runtime, cpu);
    auto s_cpu = scale->to(runtime, cpu);
    auto out_cpu = infinilm::runtime::Tensor::empty({out_features, kv_lora}, kv_b_proj_->dtype(), cpu);
    const auto *w = reinterpret_cast<const std::int8_t *>(w_cpu->data());
    const auto *s = reinterpret_cast<const float *>(s_cpu->data());
    const auto out_dtype = kv_b_proj_->dtype();
    const size_t n = static_cast<size_t>(out_features) * kv_lora;
    if (out_dtype == infinilm::runtime::DataType::kBFloat16) {
        auto *dst = reinterpret_cast<std::uint16_t *>(out_cpu->data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = f32_to_bf16(static_cast<float>(w[i]) * s[i / kv_lora]);
        }
    } else if (out_dtype == infinilm::runtime::DataType::kFloat32) {
        auto *dst = reinterpret_cast<float *>(out_cpu->data());
        for (size_t i = 0; i < n; ++i) {
            dst[i] = static_cast<float>(w[i]) * s[i / kv_lora];
        }
    } else {
        throw std::runtime_error("GlmMLAAttention: kv_b dequantization supports bfloat16/float32 models");
    }
    auto out_dev = infinilm::runtime::Tensor::empty(runtime, {out_features, kv_lora}, out_dtype);
    runtime.memcpyH2D(out_dev->data(), out_cpu->data(), out_dev->nbytes(), false);
    runtime.syncStream();
    kv_b_dequant_ = out_dev;
}

infinilm::runtime::Tensor GlmMLAAttention::kv_b_weight_3d_(infinilm::runtime::Runtime &runtime) const {
    // Lazy so the matrix is also available when weights were not loaded
    // (`skip_load`): the hook below only runs after a real checkpoint load.
    if (!kv_b_dequant_) {
        dequantize_kv_b_(runtime);
    }
    return kv_b_dequant_->view({num_attention_heads_, qk_nope_head_dim_ + v_head_dim_, kv_lora_rank_});
}

infinilm::runtime::Tensor GlmMLAAttention::project_q_nope_to_latent_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &q_nope) const {
    const size_t ntokens = q_nope->shape()[0];
    auto q_nope_by_head = q_nope->permute({1, 0, 2});
    auto w_uk_t = kv_b_weight_3d_(runtime)->narrow({{1, 0, qk_nope_head_dim_}});
    auto q_latent = infinilm::runtime::Tensor::empty(
        runtime, {ntokens, num_attention_heads_, kv_lora_rank_}, q_nope_by_head->dtype());
    auto bmm_config = infini::ops::Bmm::DefaultConfig(runtime.device().type());
    infinilm::execution::submit<infini::ops::Bmm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        bmm_config, q_nope_by_head, w_uk_t, q_latent->permute({1, 0, 2}));
    INFINILM_TRACE_OP(Bmm, q_latent);
    return q_latent;
}

infinilm::runtime::Tensor GlmMLAAttention::project_latent_to_value_(infinilm::runtime::Runtime &runtime, const infinilm::runtime::Tensor &attn_output,
                                                                    size_t batch_size,
                                                                    size_t seq_len) const {
    const size_t ntokens = batch_size * seq_len;
    const auto out_shape = attn_output->shape();
    const size_t out_head_dim = out_shape.back();
    infinilm::runtime::Tensor latent;
    if (out_head_dim == kv_lora_rank_) {
        latent = attn_output->view({ntokens, num_attention_heads_, kv_lora_rank_});
    } else {
        latent = attn_output->view({ntokens, num_attention_heads_, mla_head_dim_})
                     ->narrow({{2, 0, kv_lora_rank_}})
                     ->contiguous(runtime);
    }
    auto latent_by_head = latent->permute({1, 0, 2});
    auto w_uv = kv_b_weight_3d_(runtime)
                    ->narrow({{1, qk_nope_head_dim_, v_head_dim_}})
                    ->permute({0, 2, 1});
    auto value = infinilm::runtime::Tensor::empty(
        runtime, {batch_size, seq_len, num_attention_heads_ * v_head_dim_}, latent_by_head->dtype());
    auto bmm_config = infini::ops::Bmm::DefaultConfig(runtime.device().type());
    infinilm::execution::submit<infini::ops::Bmm>(
        runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
        bmm_config, latent_by_head, w_uv,
        value->view({ntokens, num_attention_heads_, v_head_dim_})->permute({1, 0, 2}));
    INFINILM_TRACE_OP(Bmm, value);
    auto output = o_proj_->forward(runtime, value);
    // Match legacy stack: finish sparse attention + TP o_proj before advancing to
    // the next layer during prefill; decode defers sync to end-of-graph.
    if (use_sparse_ && tp_size_ > 1 && !runtime.isGraphRecording() && seq_len > 8) {
        runtime.syncStream();
    }
    return output;
}

infinilm::runtime::Tensor GlmMLAAttention::forward(const infinilm::runtime::Tensor &positions,
                                                   const infinilm::runtime::Tensor &hidden_states,
                                                   infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    if (::infinilm::backends::AttentionBackend::STATIC_ATTN == attention_backend_) {
        return forward_static_(positions, hidden_states, forward_context);
    }
    return forward_paged_(positions, hidden_states, forward_context);
}

infinilm::runtime::Tensor GlmMLAAttention::forward_static_(const infinilm::runtime::Tensor &position_ids,
                                                           const infinilm::runtime::Tensor &hidden_states,
                                                           infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    const size_t ntokens = batch_size * seq_len;
    auto hidden_states_mutable = hidden_states;

    infinilm::runtime::Tensor q_lora_raw;
    infinilm::runtime::Tensor compressed;
    if (fused_qkv_a_proj_) {
        auto qkv_a = fused_qkv_a_proj_->forward(runtime, hidden_states_mutable)
                         ->view({ntokens, q_lora_rank_ + kv_lora_rank_ + qk_rope_head_dim_});
        q_lora_raw = qkv_a->narrow({{1, 0, q_lora_rank_}});
        compressed = qkv_a->narrow({{1, q_lora_rank_, kv_lora_rank_ + qk_rope_head_dim_}});
    } else {
        q_lora_raw = q_a_proj_->forward(runtime, hidden_states_mutable)->view({ntokens, q_lora_rank_});
        compressed = kv_a_proj_with_mqa_->forward(runtime, hidden_states_mutable)->view({ntokens, kv_lora_rank_ + qk_rope_head_dim_});
    }
    debug::maybe_dump_q_lora(runtime, q_lora_raw, layer_idx_, ntokens);
    auto q_lora = q_a_layernorm_->forward(runtime, q_lora_raw);
    auto q = q_b_proj_->forward(runtime, q_lora)->view({ntokens, num_attention_heads_, q_head_dim_});
    auto q_nope = q->narrow({{2, 0, qk_nope_head_dim_}});
    auto q_pe = q->narrow({{2, qk_nope_head_dim_, qk_rope_head_dim_}})->contiguous(runtime);

    auto compressed_kv = compressed->narrow({{1, 0, kv_lora_rank_}})->contiguous(runtime);
    auto k_pe = compressed->narrow({{1, kv_lora_rank_, qk_rope_head_dim_}})->contiguous(runtime);

    auto kv_norm = kv_a_layernorm_->forward(runtime, compressed_kv);
    auto pos_shape = position_ids->shape();
    auto pos_ids = pos_shape.size() == 2 ? position_ids->contiguous(runtime)->view({ntokens}) : position_ids_for_rope_(runtime, position_ids);
    // One in-place fused RoPE launch for q and k (both operands are fresh contiguous tensors).
    auto k_pe_rope = k_pe->view({ntokens, 1, qk_rope_head_dim_});
    std::tie(q_pe, k_pe_rope) = rotary_emb_->forward(runtime, q_pe, k_pe_rope, q_pe, k_pe_rope, pos_ids);

    auto q_latent = project_q_nope_to_latent_(runtime, q_nope);
    const std::vector<infinilm::runtime::Tensor> query_parts{q_latent, q_pe};
    auto query_shape = query_parts[0]->shape();
    query_shape[2] = query_parts[0]->size(2) + query_parts[1]->size(2);
    auto packed_query_states = infinilm::execution::cat_alloc(runtime, query_parts, 2, query_shape);
    auto query_states = packed_query_states->view({batch_size, seq_len, num_attention_heads_, mla_head_dim_});
    const std::vector<infinilm::runtime::Tensor> key_parts{kv_norm->view({ntokens, 1, kv_lora_rank_}), k_pe_rope};
    auto key_shape = key_parts[0]->shape();
    key_shape[2] = key_parts[0]->size(2) + key_parts[1]->size(2);
    auto packed_key_states = infinilm::execution::cat_alloc(runtime, key_parts, 2, key_shape);
    auto key_states = packed_key_states
                          ->view({batch_size, seq_len, 1, mla_head_dim_});
    const std::vector<int> value_padding{0, static_cast<int>(qk_rope_head_dim_)};
    auto value_states = infinilm::execution::pad_constant_alloc(runtime, kv_norm->view({batch_size, seq_len, 1, kv_lora_rank_}), value_padding, 0.0);
    INFINILM_TRACE_OP(Pad, value_states);

    auto attn_output = latent_attn_->forward(query_states, key_states, value_states, forward_context);
    return project_latent_to_value_(runtime, attn_output, batch_size, seq_len);
}

infinilm::runtime::Tensor GlmMLAAttention::forward_paged_(const infinilm::runtime::Tensor &position_ids,
                                                          const infinilm::runtime::Tensor &hidden_states,
                                                          infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto shape = hidden_states->shape();
    const size_t batch_size = shape[0];
    const size_t seq_len = shape[1];
    ASSERT_EQ(batch_size, 1);
    auto hidden_states_mutable = hidden_states;

    infinilm::runtime::Tensor q_lora_raw;
    infinilm::runtime::Tensor compressed_kv;
    infinilm::runtime::Tensor k_pe_2d;
    infinilm::runtime::Tensor k_pe_rope;
    if (fused_qkv_a_proj_) {
        const size_t total_a = q_lora_rank_ + kv_lora_rank_ + qk_rope_head_dim_;
        auto qkv_a = fused_qkv_a_proj_->forward(runtime, hidden_states_mutable)->view({seq_len, total_a});
        q_lora_raw = qkv_a->narrow({{1, 0, q_lora_rank_}});
        compressed_kv = qkv_a->narrow({{1, q_lora_rank_, kv_lora_rank_}});
        k_pe_2d = qkv_a->narrow({{1, q_lora_rank_ + kv_lora_rank_, qk_rope_head_dim_}});
        k_pe_rope = qkv_a->view({seq_len, 1, total_a})->narrow({{2, q_lora_rank_ + kv_lora_rank_, qk_rope_head_dim_}});
    } else {
        const size_t total_kv = kv_lora_rank_ + qk_rope_head_dim_;
        q_lora_raw = q_a_proj_->forward(runtime, hidden_states_mutable)->view({seq_len, q_lora_rank_});
        auto compressed = kv_a_proj_with_mqa_->forward(runtime, hidden_states_mutable)->view({seq_len, total_kv});
        compressed_kv = compressed->narrow({{1, 0, kv_lora_rank_}});
        k_pe_2d = compressed->narrow({{1, kv_lora_rank_, qk_rope_head_dim_}});
        k_pe_rope = compressed->view({seq_len, 1, total_kv})->narrow({{2, kv_lora_rank_, qk_rope_head_dim_}});
    }
    debug::maybe_dump_q_lora(runtime, q_lora_raw, layer_idx_, seq_len);
    auto q_lora = q_a_layernorm_->forward(runtime, q_lora_raw);
    auto q = q_b_proj_->forward(runtime, q_lora)->view({seq_len, num_attention_heads_, q_head_dim_});
    // Strided in-place views: Bmm, RotaryEmbedding, ConcatMlaQ, and Fp8MlaRmsnormCache
    // all consume row-contiguous strided views without intermediate CopyKernels.
    auto q_nope = q->narrow({{2, 0, qk_nope_head_dim_}});
    auto q_pe = q->narrow({{2, qk_nope_head_dim_, qk_rope_head_dim_}});

    auto pos_ids = position_ids_for_rope_(runtime, position_ids);
    std::tie(q_pe, k_pe_rope) = rotary_emb_->forward(runtime, q_pe, k_pe_rope, q_pe, k_pe_rope, pos_ids);

    auto q_latent = project_q_nope_to_latent_(runtime, q_nope);
    const bool dump_dsa = layer_idx_ <= 1 && debug::prefill_dump_active();
    const std::string dp = layer_idx_ == 0 ? "" : "l" + std::to_string(layer_idx_) + "_";
    if (dump_dsa) {
        debug::dump_any(runtime, q_nope, dp + "dsa_q_nope");
        debug::dump_any(runtime, q_pe, dp + "dsa_q_pe");
        debug::dump_any(runtime, k_pe_rope, dp + "dsa_k_pe_rope");
        debug::dump_any(runtime, q_latent, dp + "dsa_q_latent");
    }
    if (use_sparse_) {
        auto query_states = infinilm::runtime::Tensor::empty(
            runtime, {seq_len, num_attention_heads_, mla_head_dim_}, q_pe->dtype());
        try {
            infinilm::execution::submit<infini::ops::ConcatMlaQ>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::ConcatMlaQ::DefaultConfig(runtime.device().type()),
                q_latent, q_pe, query_states);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("ConcatMlaQ: ") + e.what());
        }
        INFINILM_TRACE_OP(ConcatMlaQ, query_states);
        if (dump_dsa) {
            debug::dump_any(runtime, query_states, dp + "dsa_query_states");
        }

        auto &attn_metadata = forward_context.attn_metadata;
        if (layer_idx_ >= forward_context.mla_fp8_cache_vec.size()
            || !forward_context.mla_fp8_cache_vec[layer_idx_]) {
            throw std::runtime_error("GlmMLAAttention: FP8 MLA cache is not allocated");
        }
        auto block_tables = attn_metadata.block_tables;
        auto slot_mapping = attn_metadata.slot_mapping;
        auto total_sequence_lengths = attn_metadata.total_sequence_lengths;
        ASSERT(block_tables.has_value());
        ASSERT(slot_mapping.has_value());
        ASSERT(total_sequence_lengths.has_value());
        auto &mla_cache = forward_context.mla_fp8_cache_vec[layer_idx_];
        const bool use_vendor = forward_context.mla_vendor_cache_vec.size()
                                 == forward_context.mla_fp8_cache_vec.size()
                             && forward_context.mla_vendor_cache_vec[layer_idx_];
        std::optional<infinilm::runtime::Tensor> vendor_cache;
        if (use_vendor) {
            vendor_cache = forward_context.mla_vendor_cache_vec[layer_idx_];
        }
        auto rope_cache = k_pe_2d;
        try {
            infinilm::execution::submit<infini::ops::Fp8MlaRmsnormCache>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Fp8MlaRmsnormCache::DefaultConfig(runtime.device().type()),
                compressed_kv, kv_a_layernorm_->weight(), rope_cache, slot_mapping.value(),
                kv_a_layernorm_->eps(), mla_cache, vendor_cache);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("Fp8MlaRmsnormCache: ") + e.what());
        }
        INFINILM_TRACE_OP(Fp8MlaRmsnormCache, mla_cache);

        const bool is_prefill = seq_len != total_sequence_lengths.value()->size(0);
        if (use_dense_mla_ && !is_prefill) {
            if (!use_vendor || !vendor_cache.has_value()) {
                throw std::runtime_error(
                    "GlmMLAAttention: INFINILM_GLM_DENSE_MLA requires BF16 vendor MLA cache");
            }
            auto to_i32 = [&](const infinilm::runtime::Tensor &tensor) {
                if (tensor->dtype() == infinilm::runtime::DataType::kInt32) {
                    return tensor;
                }
                auto out = infinilm::runtime::Tensor::empty(
                    runtime, tensor->shape(), infinilm::runtime::DataType::kInt32);
                infinilm::execution::submit<infini::ops::Cast>(
                    runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                    infini::ops::Cast::DefaultConfig(runtime.device().type()), tensor, out);
                return out;
            };
            auto paged_kv_cache = vendor_cache.value();
            const size_t block_size = paged_kv_cache->size(1);
            const size_t max_context_len = attn_metadata.logical_kv_upper_bound > 0
                                             ? attn_metadata.logical_kv_upper_bound
                                             : (block_tables.value()->size(1) * block_size);
            auto attn_output = infinilm::runtime::Tensor::empty(
                runtime, {seq_len, num_attention_heads_, kv_lora_rank_}, query_states->dtype());
            auto softmax_lse = infinilm::runtime::Tensor::empty(
                runtime, {seq_len, num_attention_heads_}, infinilm::runtime::DataType::kFloat32);
            auto paged_config = infini::ops::PagedAttentionMla::DefaultConfig(runtime.device().type());
            paged_config.set_implementation_index(16);
            infinilm::execution::submit<infini::ops::PagedAttentionMla>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                paged_config,
                attn_output, query_states, paged_kv_cache, static_cast<double>(softmax_scale_),
                to_i32(block_tables.value()), to_i32(total_sequence_lengths.value()),
                static_cast<int64_t>(max_context_len), softmax_lse);
            INFINILM_TRACE_OP(PagedAttentionMla, attn_output);
            return project_latent_to_value_(runtime, attn_output, batch_size, seq_len);
        }

        auto &topk_indices_opt = forward_context.dsa_topk_indices;
        if (!topk_indices_opt.has_value()) {
            throw std::runtime_error("GlmMLAAttention: sparse topk buffer is not allocated");
        }
        auto topk_indices = topk_indices_opt.value();
        if (!skip_topk_) {
            indexer_->forward(runtime, hidden_states, q_lora, pos_ids, topk_indices, forward_context);
        }
        if (!forward_context.dsa_request_ids.has_value()) {
            throw std::runtime_error("GlmMLAAttention: sparse request ids are not allocated");
        }
        auto request_ids = forward_context.dsa_request_ids.value();
        if (request_ids->numel() < seq_len) {
            throw std::runtime_error("GlmMLAAttention: sparse request ids are shorter than the token batch");
        }
        if (request_ids->numel() != seq_len) {
            request_ids = request_ids->narrow({{0, 0, seq_len}});
        }
        auto global_indices = infinilm::runtime::Tensor::empty(
            runtime, {seq_len, topk_indices->size(1)}, infinilm::runtime::DataType::kInt32);
        try {
            infinilm::execution::submit<infini::ops::MapDecodeRequestBlockIndices>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::MapDecodeRequestBlockIndices::DefaultConfig(runtime.device().type()),
                request_ids, block_tables.value(), topk_indices,
                static_cast<int64_t>(mla_cache->size(1)), global_indices);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("MapDecodeRequestBlockIndices: ") + e.what());
        }
        INFINILM_TRACE_OP(MapDecodeRequestBlockIndices, global_indices);
        auto sparse_indices = global_indices->view({seq_len, 1, global_indices->size(1)});
        auto topk_lens = infinilm::runtime::Tensor::empty(
            runtime, {seq_len}, infinilm::runtime::DataType::kInt32);
        try {
            infinilm::execution::submit<infini::ops::TopkIndicesContextLens>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::TopkIndicesContextLens::DefaultConfig(runtime.device().type()),
                sparse_indices, topk_lens);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("TopkIndicesContextLens: ") + e.what());
        }
        INFINILM_TRACE_OP(TopkIndicesContextLens, topk_lens);
        if (dump_dsa) {
            debug::dump_any(runtime, global_indices, dp + "dsa_topk_global");
            debug::dump_any(runtime, topk_lens, dp + "dsa_topk_lens");
            debug::dump_any(runtime, topk_indices, dp + "dsa_topk_indices");
            debug::dump_any(runtime, request_ids, dp + "dsa_request_ids");
            debug::dump_any(runtime, block_tables.value(), dp + "dsa_block_tables");
        }

        auto attention_cache = use_vendor ? vendor_cache.value() : mla_cache;
        if (dump_dsa) {
            debug::dump_any(runtime, attention_cache->narrow({{0, 0, 2}}), dp + "dsa_vendor_cache_b01");
        }
        auto sparse_kv_cache = attention_cache->view(
            {attention_cache->size(0) * attention_cache->size(1), 1, attention_cache->size(2)});
        auto attn_output = infinilm::runtime::Tensor::empty(
            runtime, {seq_len, num_attention_heads_, kv_lora_rank_}, query_states->dtype());
        if (use_vendor) {
            auto sparse_config = infini::ops::SparseFlashMla::DefaultConfig(runtime.device().type());
            sparse_config.set_implementation_index(16); // linked Torch backend
            infinilm::execution::submit<infini::ops::SparseFlashMla>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                sparse_config,
                query_states, sparse_kv_cache, sparse_indices, topk_lens,
                static_cast<double>(softmax_scale_),
                std::optional<infinilm::runtime::Tensor>{}, attn_output);
            INFINILM_TRACE_OP(SparseFlashMla, attn_output);
        } else {
            try {
                infinilm::execution::submit<infini::ops::Fp8SparseMla>(
                    runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                    infini::ops::Fp8SparseMla::DefaultConfig(runtime.device().type()),
                    query_states, sparse_kv_cache, sparse_indices, topk_lens,
                    static_cast<double>(softmax_scale_), attn_output);
            } catch (const std::exception &e) {
                throw std::runtime_error(std::string("Fp8SparseMla: ") + e.what());
            }
            INFINILM_TRACE_OP(Fp8SparseMla, attn_output);
        }
        if (dump_dsa) {
            debug::dump_any(runtime, attn_output, dp + "dsa_attn_output");
        }
        auto sparse_output = project_latent_to_value_(runtime, attn_output, batch_size, seq_len);
        if (dump_dsa) {
            debug::dump_any(runtime, sparse_output, "dsa_projected");
        }
        return sparse_output;
    }
    auto kv_norm = kv_a_layernorm_->forward(runtime, compressed_kv);
    const std::vector<infinilm::runtime::Tensor> query_parts{q_latent, q_pe};
    auto query_shape = query_parts[0]->shape();
    query_shape[2] = query_parts[0]->size(2) + query_parts[1]->size(2);
    auto query_states = infinilm::execution::cat_alloc(runtime, query_parts, 2, query_shape);
    const std::vector<infinilm::runtime::Tensor> key_parts{kv_norm->view({seq_len, 1, kv_lora_rank_}), k_pe_rope};
    auto key_shape = key_parts[0]->shape();
    key_shape[2] = key_parts[0]->size(2) + key_parts[1]->size(2);
    auto key_states = infinilm::execution::cat_alloc(runtime, key_parts, 2, key_shape);
    auto value_states = kv_norm->view({seq_len, 1, kv_lora_rank_});

    auto &attn_metadata = forward_context.attn_metadata;
    auto &kv_cache = forward_context.kv_cache_vec[layer_idx_];

    auto block_tables = attn_metadata.block_tables;
    auto slot_mapping = attn_metadata.slot_mapping;
    auto total_sequence_lengths = attn_metadata.total_sequence_lengths;
    auto input_offsets = attn_metadata.input_offsets;
    auto cu_seqlens = attn_metadata.cu_seqlens;
    ASSERT(block_tables.has_value());
    ASSERT(slot_mapping.has_value());
    ASSERT(total_sequence_lengths.has_value());

    auto k_cache_layer = kv_cache->narrow({{3, 0, mla_head_dim_}});
    auto v_cache_layer = kv_cache->narrow({{3, mla_head_dim_, kv_lora_rank_}});
    // The fused MLA cache is [blocks, 1, block_size, dim] (k|v packed in the
    // last dim), while `ReshapeAndCacheFlash` expects
    // [blocks, block_size, heads, dim]. Permute to that view for the cache
    // write; the attention operators below keep the fused layout.
    auto k_cache_write = k_cache_layer->permute({0, 2, 1, 3});
    auto v_cache_write = v_cache_layer->permute({0, 2, 1, 3});
    const auto &paged_mapping = slot_mapping.value();
    const auto paged_config = infinilm::execution::paged_cache_checks::validate(
        runtime, k_cache_write, v_cache_write, key_states, value_states, paged_mapping);
    if (paged_config) {
        const auto paged_tokens = paged_mapping->size(0);
        const infini::ops::Tensor paged_scale{nullptr, {1}, infinilm::runtime::DataType::kFloat32, runtime.device()};
        const std::string paged_mode{"auto"};
        for (infinilm::runtime::Size paged_start = 0; paged_start < paged_tokens;) {
            const auto paged_count = std::min<infinilm::runtime::Size>(32768, paged_tokens - paged_start);
            auto paged_key = key_states->narrow({{0, paged_start, paged_count}});
            auto paged_value = value_states->narrow({{0, paged_start, paged_count}});
            auto paged_slots = paged_mapping->narrow({{0, paged_start, paged_count}});
            infinilm::execution::submit<infini::ops::ReshapeAndCacheFlash>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay, *paged_config,
                paged_key, paged_value, paged_slots, paged_scale, paged_scale, paged_mode, k_cache_write, v_cache_write);
            INFINILM_TRACE_OP(PagedCaching, k_cache_layer);
            paged_start += paged_count;
        }
    }

    auto attn_output = infinilm::runtime::Tensor::empty(runtime, {seq_len, num_attention_heads_, kv_lora_rank_}, query_states->dtype());
    const bool is_prefill = (seq_len != total_sequence_lengths.value()->shape()[0]);
    if (is_prefill) {
        ASSERT(input_offsets.has_value());
        ASSERT(cu_seqlens.has_value());
        if (attention_backend_ == ::infinilm::backends::AttentionBackend::FLASH_ATTN && mla_head_dim_ <= 256) {
            // Flash-attn varlen supports head dims up to 256 for dense K/V.
            // The packed MLA query/kv head dim is kv_lora_rank +
            // qk_rope_head_dim (576 for 021), so this branch only serves
            // small-latent MLA configs; larger latents use the paged latent
            // cache below, where the varlen provider dispatch covers MLA.
            const size_t num_reqs = total_sequence_lengths.value()->shape()[0];
            ASSERT(num_reqs > 0);
            ASSERT_EQ(seq_len % num_reqs, 0);
            const auto max_seqlen = seq_len / num_reqs;
            if (max_seqlen > static_cast<size_t>(std::numeric_limits<int64_t>::max())) {
                throw std::invalid_argument("MLA prefill maximum length exceeds int64");
            }
            // K/V are dense prompt tensors. Passing block_tables here makes the
            // varlen backend interpret them as a paged KV cache.
            infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Config::Automatic(),
                query_states, key_states, value_states, input_offsets.value(), cu_seqlens.value(),
                std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{},
                static_cast<int64_t>(max_seqlen), static_cast<int64_t>(max_seqlen),
                0.0, std::optional<double>{softmax_scale_}, true, std::vector<int64_t>{-1, -1}, 0.0, false, false,
                attn_output, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
            INFINILM_TRACE_OP(MultiheadAttentionVarlen, attn_output);
        } else {
            // Packed MLA head dims beyond flash-attention's 256 range read
            // the paged latent cache through the same `FlashAttnVarlenFunc`
            // interface: automatic dispatch serves MLA q/k head dim 576 with
            // a separate 512 value latent from the fused cache. Both
            // backends share this path.
            // The paged K/V convention is [blocks, page, heads, dim] while
            // the fused MLA cache is [blocks, heads, page, dim] (k|v packed
            // in the last dim); permute the layer views to match, the same
            // as the cache write above.
            // cum_seq_lens_q describes the query token layout (offsets per
            // sequence, i.e. input_offsets); cu_seqlens carries the
            // cumulative per-sequence total KV lengths.
            const auto block_width = block_tables.value()->shape().at(1);
            const auto page_size = k_cache_layer->shape().at(2);
            const auto max_length = static_cast<size_t>(std::numeric_limits<int64_t>::max());
            if (seq_len > max_length || (page_size != 0 && block_width > max_length / page_size)) {
                throw std::invalid_argument("MLA prefill maximum length exceeds int64");
            }
            const auto max_seqlen_k = block_width * page_size;
            auto k_cache_paged = k_cache_layer->permute({0, 2, 1, 3});
            auto v_cache_paged = v_cache_layer->permute({0, 2, 1, 3});
            infinilm::execution::submit<infini::ops::FlashAttnVarlenFunc>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Config::Automatic(),
                query_states, k_cache_paged, v_cache_paged,
                input_offsets.value(), cu_seqlens.value(),
                std::optional<infinilm::runtime::Tensor>{},
                std::optional<infinilm::runtime::Tensor>{block_tables.value()},
                static_cast<int64_t>(seq_len), static_cast<int64_t>(max_seqlen_k),
                0.0, std::optional<double>{softmax_scale_}, true, std::vector<int64_t>{-1, -1}, 0.0, false, false,
                attn_output, std::optional<infinilm::runtime::Tensor>{}, std::optional<infinilm::runtime::Tensor>{});
            INFINILM_TRACE_OP(MultiheadAttentionVarlen, attn_output);
        }
    } else {
        ASSERT(query_states->ndim() == 3);
        // MLA decode attention over the paged latent cache through the
        // `FlashAttnWithKvcache` interface: automatic dispatch serves MLA
        // q/k head dim 576 with a separate 512 value latent from the fused
        // cache. Both backends share this path. q is
        // [num_seqs, 1, num_heads, qk_head_dim] and out is
        // [num_seqs, 1, num_heads, kv_lora_rank]; in decode num_seqs=1.
        const auto kv_query = query_states->unsqueeze(1);
        const auto kv_output = attn_output->unsqueeze(1);
        // The paged K/V convention is [blocks, page, heads, dim]; permute
        // the fused-cache layer views to match, the same as prefill above.
        const auto k_cache_paged = k_cache_layer->permute({0, 2, 1, 3});
        const auto v_cache_paged = v_cache_layer->permute({0, 2, 1, 3});
        const std::optional<infinilm::runtime::Tensor> kv_none;
        const auto kv_window = std::vector<int64_t>{-1, -1};
        const auto kv_bound = infinilm::layers::attention::detail::check_kvcache(
            runtime, kv_output, kv_query, k_cache_paged, v_cache_paged,
            total_sequence_lengths.value(), block_tables.value(), std::nullopt,
            attn_metadata.logical_kv_upper_bound);
        infini::ops::FlashAttnWithKvcacheConfig kv_config(kv_bound);
        kv_config.set_implementation_index(infini::ops::Config::kAutomaticImplementation);
        infinilm::execution::submit<infini::ops::FlashAttnWithKvcache>(
            runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
            kv_config, kv_query, k_cache_paged, v_cache_paged, kv_none,
            kv_none, kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{total_sequence_lengths.value()},
            kv_none, kv_none,
            std::optional<infinilm::runtime::Tensor>{block_tables.value()},
            kv_none, std::optional<double>{softmax_scale_}, true, kv_window,
            double{0.0}, true, int64_t{0}, false, kv_output, kv_none);
        INFINILM_TRACE_OP(MhaKVCache, kv_output);
    }
    return project_latent_to_value_(runtime, attn_output, batch_size, seq_len);
}

} // namespace infinilm::models::glm_moe_dsa
