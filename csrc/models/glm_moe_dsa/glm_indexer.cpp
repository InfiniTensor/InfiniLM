#include "glm_indexer.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/linear/dense.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "runtime/runtime.hpp"

#include <base/compute_block_sparse_mqa_logits.h>
#include <base/fill.h>
#include <base/fp8_indexer_logits.h>
#include <base/fused_deepseek_v2_indexer_postprocess.h>
#include <base/fused_fp8_indexer.h>
#include <base/select_decode_topk_block_indices.h>
#include <base/select_prefill_topk_block_indices.h>

#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace infinilm::models::glm_moe_dsa {

GlmIndexer::GlmIndexer(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       size_t layer_idx,
                       const engine::distributed::RankInfo &rank_info) {
    runtime.assertOwnerThread();
    if (runtime.isGraphRecording()) {
        throw std::logic_error("GlmIndexer construction requires eager Runtime");
    }
    if (!model_config) {
        throw std::invalid_argument("GlmIndexer requires configuration");
    }
    layer_idx_ = layer_idx;
    num_heads_ = model_config->get<size_t>("index_n_heads");
    head_dim_ = model_config->get<size_t>("index_head_dim");
    rope_dim_ = model_config->get<size_t>("qk_rope_head_dim");
    topk_tokens_ = model_config->get<size_t>("index_topk");
    weights_scale_ = 1.0f / std::sqrt(static_cast<float>(head_dim_ * num_heads_));
    tp_rank_ = rank_info.tp_rank;
    tp_size_ = rank_info.tp_size;
    communicator_ = rank_info.comm;
    if ((tp_size_ > 1 && communicator_ == nullptr) || num_heads_ == 0 || head_dim_ == 0
        || topk_tokens_ == 0 || rope_dim_ % 2) {
        throw std::invalid_argument("GlmIndexer configuration is invalid");
    }

    const auto &dtype{model_config->get_dtype()};
    const auto quantization = model_config->get_quantization_method();
    const size_t hidden_size = model_config->get<size_t>("hidden_size");
    const size_t q_lora_rank = model_config->get<size_t>("q_lora_rank");
    wq_b_ = this->bind_child("wq_b", std::make_shared<std::remove_reference_t<decltype(*wq_b_)>>(
                                         runtime, q_lora_rank, num_heads_ * head_dim_, quantization, false, dtype));
    wk_ = this->bind_child("wk", std::make_shared<std::remove_reference_t<decltype(*wk_)>>(
                                     runtime, hidden_size, head_dim_, quantization, false, dtype));
    weights_proj_ = this->bind_child("weights_proj", std::make_shared<std::remove_reference_t<decltype(*weights_proj_)>>(
                                                         runtime, hidden_size, num_heads_, false, dtype));
    k_norm_ = this->bind_child("k_norm", std::make_shared<std::remove_reference_t<decltype(*k_norm_)>>(
                                             runtime, head_dim_, 1e-6, dtype));
    rotary_emb_ = infinilm::layers::rotary_embedding::get_rope(
        runtime, model_config, head_dim_, rope_dim_,
        model_config->get<size_t>("max_position_embeddings"),
        model_config->get<double>("rope_theta"),
        infinilm::layers::RoPE::Algo::GPT_J, dtype, runtime.device());
    cos_sin_cache_ = rotary_emb_->cos_sin_cache();
    if (!cos_sin_cache_ || cos_sin_cache_->dtype() != dtype || cos_sin_cache_->size(1) != rope_dim_) {
        throw std::runtime_error("GlmIndexer requires a packed bf16 RoPE cos/sin cache");
    }
}

namespace {
std::uint16_t f32_to_bf16_idx(float v) {
    std::uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return static_cast<std::uint16_t>(bits >> 16);
}
} // namespace

void GlmIndexer::process_weights_after_loading(infinilm::runtime::Runtime &runtime, bool /*pre_transpose*/) {
    runtime.assertOwnerThread();
    auto wk_w = wk_->weight();
    auto wp_w = weights_proj_->weight();
    if (!wk_w || !wp_w || wk_w->ndim() != 2 || wp_w->ndim() != 2) {
        return;
    }
    const size_t hidden = wp_w->size(1);
    if (wp_w->size(0) != num_heads_ || wp_w->dtype() != k_norm_->dtype()) {
        return;
    }
    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    const auto out_dtype = wp_w->dtype();
    const bool runtime_layout = (wk_w->size(0) == hidden && wk_w->size(1) == head_dim_);
    const bool ckpt_layout = (wk_w->size(0) == head_dim_ && wk_w->size(1) == hidden);
    if (!runtime_layout && !ckpt_layout) {
        return;
    }
    infinilm::runtime::Tensor wk_bf16_cpu;
    if (wk_w->dtype() == out_dtype) {
        auto out_in = runtime_layout ? wk_w->permute({1, 0})->contiguous(runtime) : wk_w;
        wk_bf16_cpu = out_in->to(runtime, cpu);
        runtime.syncStream();
    } else if (wk_w->dtype() == infinilm::runtime::DataType::kInt8) {
        auto wk_scale = wk_->get_parameter_ref("weight_scale").tensor();
        if (!wk_scale || wk_scale->dtype() != infinilm::runtime::DataType::kFloat32
            || wk_scale->numel() != static_cast<std::int64_t>(head_dim_)) {
            return;
        }
        auto w_cpu = runtime_layout ? wk_w->permute({1, 0})->contiguous(runtime)->to(runtime, cpu)
                                    : wk_w->to(runtime, cpu);
        auto s_cpu = wk_scale->to(runtime, cpu);
        runtime.syncStream();
        wk_bf16_cpu = infinilm::runtime::Tensor::empty({head_dim_, hidden}, out_dtype, cpu);
        const auto *w = reinterpret_cast<const std::int8_t *>(w_cpu->data());
        const auto *s = reinterpret_cast<const float *>(s_cpu->data());
        const size_t n = head_dim_ * hidden;
        if (out_dtype == infinilm::runtime::DataType::kBFloat16) {
            auto *dst = reinterpret_cast<std::uint16_t *>(wk_bf16_cpu->data());
            for (size_t i = 0; i < n; ++i) {
                dst[i] = f32_to_bf16_idx(static_cast<float>(w[i]) * s[i / hidden]);
            }
        } else if (out_dtype == infinilm::runtime::DataType::kFloat32) {
            auto *dst = reinterpret_cast<float *>(wk_bf16_cpu->data());
            for (size_t i = 0; i < n; ++i) {
                dst[i] = static_cast<float>(w[i]) * s[i / hidden];
            }
        } else {
            return;
        }
    } else {
        return;
    }
    auto wp_cpu = wp_w->to(runtime, cpu);
    runtime.syncStream();
    auto fused_cpu = infinilm::runtime::Tensor::empty({head_dim_ + num_heads_, hidden}, out_dtype, cpu);
    std::memcpy(fused_cpu->data(), wk_bf16_cpu->data(), wk_bf16_cpu->nbytes());
    std::memcpy(static_cast<std::byte *>(fused_cpu->data()) + wk_bf16_cpu->nbytes(),
                wp_cpu->data(), wp_cpu->nbytes());
    auto fused_dev = infinilm::runtime::Tensor::empty(runtime, {head_dim_ + num_heads_, hidden}, out_dtype);
    runtime.memcpyH2D(fused_dev->data(), fused_cpu->data(), fused_dev->nbytes(), false);
    runtime.syncStream();
    fused_wk_weights_weight_ = fused_dev;
}

void GlmIndexer::sync_topk_indices_(infinilm::runtime::Runtime &runtime,
                                    const infinilm::runtime::Tensor &topk_indices) const {
    if (tp_size_ == 1) {
        return;
    }
    if (communicator_ == nullptr) {
        throw std::runtime_error("GlmIndexer requires a TP communicator");
    }
    infinilm::engine::distributed::allreduce_(
        runtime, topk_indices, topk_indices, infinicclSum, communicator_);
}

void GlmIndexer::forward(infinilm::runtime::Runtime &runtime,
                         const infinilm::runtime::Tensor &hidden_states,
                         const infinilm::runtime::Tensor &q_lora,
                         const infinilm::runtime::Tensor &positions,
                         const infinilm::runtime::Tensor &topk_indices,
                         infinilm::global_state::ForwardContext &forward_context) const {
    runtime.assertOwnerThread();
    const size_t num_tokens = positions->numel();
    if (topk_indices->shape() != infinilm::runtime::Shape{num_tokens, topk_tokens_}) {
        throw std::runtime_error("GlmIndexer: invalid topk buffer shape");
    }
    auto &attn_metadata = forward_context.attn_metadata;
    if (layer_idx_ >= forward_context.indexer_cache_vec.size()
        || !forward_context.indexer_cache_vec[layer_idx_]) {
        throw std::runtime_error("GlmIndexer: indexer cache is not allocated");
    }
    if (!attn_metadata.slot_mapping.has_value() || !attn_metadata.block_tables.has_value()
        || !attn_metadata.total_sequence_lengths.has_value()
        || !forward_context.dsa_request_ids.has_value()) {
        throw std::runtime_error("GlmIndexer: incomplete paged attention metadata");
    }
    auto &k_cache = forward_context.indexer_cache_vec[layer_idx_];
    const bool use_bf16_indexer = k_cache->dtype() == infinilm::runtime::DataType::kBFloat16;
    auto block_tables = attn_metadata.block_tables.value();
    auto total_sequence_lengths = attn_metadata.total_sequence_lengths.value();
    const size_t num_requests = total_sequence_lengths->numel();

    // Rank 0 computes the indices; other ranks contribute zeros and receive
    // the result through a SUM allreduce. This keeps every TP rank in lockstep
    // without duplicating the indexer GEMMs.
    // Ported from the legacy stack: with INFINILM_GLM_BF16_INDEXER_REPLICATE_ALL every TP
    // rank runs the (replicated-weight) BF16 indexer locally, trading its small GEMMs for
    // skipping the per-layer top-k collective.
    static const bool replicate_all = std::getenv("INFINILM_GLM_BF16_INDEXER_REPLICATE_ALL") != nullptr;
    const bool use_replicated_indexer = replicate_all && use_bf16_indexer;
    if (tp_size_ > 1 && tp_rank_ != 0 && !use_replicated_indexer) {
        // Zeroing must be a recorded operator: a raw memset issued once at graph record
        // time is not replayed, so these ranks would contribute stale indices to the SUM
        // allreduce (e.g. the -1 pre-fill, shifting every selected index on all ranks).
        infinilm::execution::submit<infini::ops::Fill>(
            runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
            topk_indices, 0.0, topk_indices);
        sync_topk_indices_(runtime, topk_indices);
        return;
    }

    auto q_lora_mutable = q_lora;
    auto hidden_mutable = hidden_states;
    auto q_raw = wq_b_->forward(runtime, q_lora_mutable)->view({num_tokens, num_heads_, head_dim_});
    infinilm::runtime::Tensor k_weights;
    if (fused_wk_weights_weight_) {
        auto hidden_2d = hidden_mutable->view({num_tokens, hidden_mutable->size(hidden_mutable->ndim() - 1)});
        k_weights = infinilm::layers::linear::dense_projection(
            runtime, hidden_2d, fused_wk_weights_weight_, std::nullopt, 1.0f);
    } else {
        auto k_raw = wk_->forward(runtime, hidden_mutable)->view({num_tokens, head_dim_});
        auto weights_raw = weights_proj_->forward(runtime, hidden_mutable)->view({num_tokens, num_heads_});
        const std::vector<infinilm::runtime::Tensor> key_weight_parts{k_raw, weights_raw};
        k_weights = infinilm::execution::cat_alloc(runtime, key_weight_parts, 1);
    }

    infinilm::runtime::Tensor vendor_q;
    infinilm::runtime::Tensor vendor_weights;
    infinilm::runtime::Tensor q_fp8;
    infinilm::runtime::Tensor weights_fp32;
    if (use_bf16_indexer) {
        if (!attn_metadata.input_offsets.has_value() || !attn_metadata.cu_seqlens.has_value()) {
            throw std::runtime_error("GlmIndexer: BF16 path requires input offsets and cumulative bounds");
        }
        vendor_q = infinilm::runtime::Tensor::empty(runtime, q_raw->shape(), q_raw->dtype());
        vendor_weights = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens, num_heads_}, q_raw->dtype());
        auto empty_k = infinilm::runtime::Tensor::empty(
            runtime, {0, head_dim_}, q_raw->dtype());
        auto indexer_config = infini::ops::FusedDeepseekV2IndexerPostprocess::DefaultConfig(runtime.device().type());
        indexer_config.set_implementation_index(16); // linked Torch backend
        infinilm::execution::submit<infini::ops::FusedDeepseekV2IndexerPostprocess>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            indexer_config,
            q_raw, k_weights, k_norm_->weight(), k_norm_->bias(), positions, cos_sin_cache_,
            static_cast<int64_t>(num_tokens), false, k_norm_->eps(),
            static_cast<double>(weights_scale_), attn_metadata.slot_mapping.value(),
            vendor_q, empty_k, vendor_weights, k_cache);
        INFINILM_TRACE_OP(FusedDeepseekV2IndexerPostprocess, vendor_q);
    } else {
        q_fp8 = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens, num_heads_, head_dim_}, infinilm::runtime::DataType::kUInt8);
        weights_fp32 = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens, num_heads_}, infinilm::runtime::DataType::kFloat32);
        try {
            infinilm::execution::submit<infini::ops::FusedFp8Indexer>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::FusedFp8Indexer::DefaultConfig(runtime.device().type()),
                q_raw, k_weights, k_norm_->weight(), k_norm_->bias(), positions, cos_sin_cache_,
                attn_metadata.slot_mapping.value(), static_cast<int64_t>(rope_dim_), k_norm_->eps(),
                static_cast<double>(weights_scale_), q_fp8, weights_fp32, k_cache);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("FusedFp8Indexer: ") + e.what());
        }
        INFINILM_TRACE_OP(FusedFp8Indexer, q_fp8);
    }

    const size_t block_size = k_cache->size(1);
    const size_t max_context_len = block_tables->size(1) * block_size;
    const bool is_prefill = num_tokens != num_requests;
    auto logits = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, max_context_len}, infinilm::runtime::DataType::kFloat32);
    if (use_bf16_indexer) {
        infinilm::execution::submit<infini::ops::ComputeBlockSparseMqaLogits>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::ComputeBlockSparseMqaLogits::DefaultConfig(runtime.device().type()),
            vendor_q, k_cache, attn_metadata.input_offsets.value(), attn_metadata.cu_seqlens.value(),
            block_tables, vendor_weights,
            is_prefill ? static_cast<int64_t>(num_tokens) : 1,
            static_cast<int64_t>(max_context_len), static_cast<int64_t>(max_context_len), logits);
        INFINILM_TRACE_OP(ComputeBlockSparseMqaLogits, logits);
    } else {
        try {
            infinilm::execution::submit<infini::ops::Fp8IndexerLogits>(
                runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
                infini::ops::Fp8IndexerLogits::DefaultConfig(runtime.device().type()),
                q_fp8, k_cache, block_tables, weights_fp32, positions,
                forward_context.dsa_request_ids.value(), logits);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("Fp8IndexerLogits: ") + e.what());
        }
        INFINILM_TRACE_OP(Fp8IndexerLogits, logits);
    }
    if (is_prefill) {
        if (!forward_context.dsa_cu_seqlen_ks.has_value()
            || !forward_context.dsa_cu_seqlen_ke.has_value()) {
            throw std::runtime_error("GlmIndexer: prefill cumulative bounds are not allocated");
        }
        infinilm::execution::submit<infini::ops::SelectPrefillTopkBlockIndices>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::SelectPrefillTopkBlockIndices::DefaultConfig(runtime.device().type()),
            logits, forward_context.dsa_cu_seqlen_ks.value(),
            forward_context.dsa_cu_seqlen_ke.value(), topk_indices);
        INFINILM_TRACE_OP(SelectPrefillTopkBlockIndices, topk_indices);
    } else {
        infinilm::execution::submit<infini::ops::SelectDecodeTopkBlockIndices>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::SelectDecodeTopkBlockIndices::DefaultConfig(runtime.device().type()),
            logits, total_sequence_lengths, topk_indices);
        INFINILM_TRACE_OP(SelectDecodeTopkBlockIndices, topk_indices);
    }
    if (tp_size_ > 1 && !use_replicated_indexer) {
        sync_topk_indices_(runtime, topk_indices);
    }
}

} // namespace infinilm::models::glm_moe_dsa
