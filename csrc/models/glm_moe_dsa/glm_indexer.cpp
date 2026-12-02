#include "glm_indexer.hpp"

#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../../execution/tensor_expressions.hpp"
#include "../../global_state/forward_context.hpp"
#include "../../layers/rotary_embedding/rotary_embedding.hpp"
#include "runtime/runtime.hpp"

#include <base/add.h>
#include <base/cast.h>
#include <base/fp8_indexer_logits.h>
#include <base/fused_fp8_indexer.h>
#include <base/select_decode_topk_block_indices.h>
#include <base/select_prefill_topk_block_indices.h>

#include <cmath>
#include <cstdint>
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
    auto block_tables = attn_metadata.block_tables.value();
    auto total_sequence_lengths = attn_metadata.total_sequence_lengths.value();
    const size_t num_requests = total_sequence_lengths->numel();

    // Rank 0 computes the indices; other ranks contribute zeros and receive
    // the result through a SUM allreduce. This keeps every TP rank in lockstep
    // without duplicating the indexer GEMMs.
    if (tp_size_ > 1 && tp_rank_ != 0) {
        auto topk_buffer = topk_indices;
        runtime.setDeviceMemoryAsync(topk_buffer->data(), 0, topk_buffer->nbytes(), runtime.stream());
        sync_topk_indices_(runtime, topk_indices);
        return;
    }

    auto q_lora_mutable = q_lora;
    auto hidden_mutable = hidden_states;
    auto q_raw = wq_b_->forward(runtime, q_lora_mutable)->view({num_tokens, num_heads_, head_dim_});
    auto k_raw = wk_->forward(runtime, hidden_mutable)->view({num_tokens, head_dim_});
    auto weights_raw = weights_proj_->forward(runtime, hidden_mutable)->view({num_tokens, num_heads_});
    const std::vector<infinilm::runtime::Tensor> key_weight_parts{k_raw, weights_raw};
    auto k_weights = infinilm::execution::cat_alloc(runtime, key_weight_parts, 1);

    auto q_fp8 = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, num_heads_, head_dim_}, infinilm::runtime::DataType::kUInt8);
    auto weights_fp32 = infinilm::runtime::Tensor::empty(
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

    const size_t block_size = k_cache->size(1);
    const size_t max_context_len = block_tables->size(1) * block_size;
    auto logits = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, max_context_len}, infinilm::runtime::DataType::kFloat32);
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

    const bool is_prefill = num_tokens != num_requests;
    if (is_prefill) {
        auto cu_seqlen_ks = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
        runtime.setDeviceMemoryAsync(cu_seqlen_ks->data(), 0, cu_seqlen_ks->nbytes(), runtime.stream());
        auto positions_i32 = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
        try {
            infinilm::execution::submit<infini::ops::Cast>(
                runtime, infinilm::execution::RecordingPolicy::AllowHostReplay,
                infini::ops::Cast::DefaultConfig(runtime.device().type()), positions, positions_i32);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("Cast(positions): ") + e.what());
        }
        auto ones = infinilm::runtime::Tensor::ones(
            {num_tokens}, infinilm::runtime::DataType::kInt32, runtime.device());
        auto cu_seqlen_ke = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
        try {
            infinilm::execution::submit<infini::ops::Add>(
                runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                positions_i32, ones, cu_seqlen_ke);
        } catch (const std::exception &e) {
            throw std::runtime_error(std::string("Add(cu_seqlen_ke): ") + e.what());
        }
        infinilm::execution::submit<infini::ops::SelectPrefillTopkBlockIndices>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::SelectPrefillTopkBlockIndices::DefaultConfig(runtime.device().type()),
            logits, cu_seqlen_ks, cu_seqlen_ke, topk_indices);
        INFINILM_TRACE_OP(SelectPrefillTopkBlockIndices, topk_indices);
    } else {
        infinilm::execution::submit<infini::ops::SelectDecodeTopkBlockIndices>(
            runtime, infinilm::execution::RecordingPolicy::DeviceOnly,
            infini::ops::SelectDecodeTopkBlockIndices::DefaultConfig(runtime.device().type()),
            logits, total_sequence_lengths, topk_indices);
        INFINILM_TRACE_OP(SelectDecodeTopkBlockIndices, topk_indices);
    }
    if (tp_size_ > 1) {
        sync_topk_indices_(runtime, topk_indices);
    }
}

} // namespace infinilm::models::glm_moe_dsa
