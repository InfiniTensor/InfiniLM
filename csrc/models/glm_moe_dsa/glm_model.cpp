#include "glm_model.hpp"
#include "../../backends/attention_backends.hpp"
#include "../../cache/cache.hpp"
#include "../../engine/distributed/communication_group.hpp"
#include "../../execution/submit.hpp"
#include "../deepseek_v2/deepseek_v2_for_causal_lm.hpp"
#include "../models_registry.hpp"
#include "glm_debug_dump.hpp"
#include "runtime/runtime.hpp"
#include <algorithm>
#include <base/fill.h>
#include <cmath>
#include <cstdlib>
#include <exception>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace infinilm::models::glm_moe_dsa {

bool layer_uses_moe_(const std::shared_ptr<infinilm::config::ModelConfig> &model_config, size_t layer_idx) {
    const auto &json = model_config->get_config_json();
    if (json.contains("mlp_layer_types") && json.at("mlp_layer_types").is_array()) {
        const auto &types = json.at("mlp_layer_types");
        if (layer_idx < types.size()) {
            return types.at(layer_idx).get<std::string>() == "sparse";
        }
    }
    const size_t first_k_dense_replace = model_config->get_or<size_t>("first_k_dense_replace", 0);
    const size_t moe_layer_freq = model_config->get_or<size_t>("moe_layer_freq", 1);
    return model_config->get_or<size_t>("n_routed_experts", 0) > 0 && layer_idx >= first_k_dense_replace
        && (moe_layer_freq == 0 || layer_idx % moe_layer_freq == 0);
}

bool is_decode_batch_(const infinilm::global_state::ForwardContext &forward_context, size_t num_tokens) {
    const auto &total = forward_context.attn_metadata.total_sequence_lengths;
    return total.has_value() && total.value()->numel() == num_tokens;
}

// ------------------------------------------------------------------ decoder
GlmDecoder::GlmDecoder(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       size_t layer_idx, const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
    layer_idx_ = layer_idx;
    if (runtime.isGraphRecording()) {
        throw std::logic_error("GlmDecoder construction requires eager Runtime");
    }
    if (!model_config || rank_info.device != runtime.device() || rank_info.tp_size <= 0
        || rank_info.tp_rank < 0 || rank_info.tp_rank >= rank_info.tp_size
        || (rank_info.tp_size > 1 && !rank_info.comm)) {
        throw std::invalid_argument("Invalid explicit Glm construction resources");
    }
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
        input_layernorm_ = this->bind_child("input_layernorm", std::make_shared<std::remove_reference_t<decltype(*input_layernorm_)>>(runtime, hidden_size, rms_norm_eps, dtype));
        post_attention_layernorm_ = this->bind_child("post_attention_layernorm", std::make_shared<std::remove_reference_t<decltype(*post_attention_layernorm_)>>(runtime, hidden_size, rms_norm_eps, dtype));
        self_attn_ = this->bind_child("self_attn", std::make_shared<GlmMLAAttention>(runtime, model_config, layer_idx, rank_info, attention_backend));
        use_moe_ = layer_uses_moe_(model_config, layer_idx);
        if (use_moe_) {
            moe_mlp_ = this->bind_child("mlp", std::make_shared<GlmMoE>(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
        } else {
            dense_mlp_ = this->bind_child("mlp", std::make_shared<GlmDenseMLP>(runtime, model_config, layer_idx, rank_info, attention_backend, ep_config));
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
GlmDecoder::forward(const infinilm::runtime::Tensor &positions, infinilm::runtime::Tensor &hidden_states,
                    infinilm::runtime::Tensor &residual, infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    const size_t num_tokens = hidden_states->size(0) * hidden_states->size(1);
    const bool dump = debug::prefill_dump_active();
    input_layernorm_->forward_inplace(runtime, hidden_states, residual);
    if (dump) {
        debug::dump_layer(runtime, hidden_states, layer_idx_, "input_norm");
    }
    hidden_states = self_attn_->forward(positions, hidden_states, forward_context);
    if (dump) {
        debug::dump_layer(runtime, hidden_states, layer_idx_, "attn");
    }
    post_attention_layernorm_->forward_inplace(runtime, hidden_states, residual);
    if (dump) {
        debug::dump_layer(runtime, hidden_states, layer_idx_, "post_attn_norm");
    }
    if (use_moe_) {
        hidden_states = moe_mlp_->forward(runtime, hidden_states, is_decode_batch_(forward_context, num_tokens));
    } else {
        hidden_states = dense_mlp_->forward(runtime, hidden_states);
    }
    if (dump) {
        debug::dump_layer(runtime, hidden_states, layer_idx_, "mlp");
    }
    return {hidden_states, residual};
}

// ------------------------------------------------------------------ model
GlmModel::GlmModel(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> model_config,
                   const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                   const layers::moe::EPConfig &ep_config) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        const auto &dtype{model_config->get_dtype()};
        const size_t vocab_size = model_config->get<size_t>("vocab_size");
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const size_t num_hidden_layers = model_config->get<size_t>("num_hidden_layers");
        const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
        dtype_ = dtype;
        hidden_size_ = hidden_size;
        pp_size_ = static_cast<size_t>(rank_info.pp_size);
        pp_stage_ = static_cast<size_t>(rank_info.pp_stage);
        tp_size_ = static_cast<size_t>(rank_info.tp_size);
        tp_rank_ = static_cast<size_t>(rank_info.tp_rank);
        tp_comm_ = rank_info.comm;
        world_comm_ = rank_info.world_comm;
        const auto boundaries = glm_pipeline_layer_boundaries(model_config, rank_info.pp_size);
        layer_start_ = boundaries[pp_stage_];
        layer_end_ = boundaries[pp_stage_ + 1];
        const auto &config_json = model_config->get_config_json();
        const auto indexer_types = config_json.value("indexer_types", nlohmann::json::array());
        stage_boundary_needs_topk_.reserve(pp_size_ - 1);
        for (size_t stage = 0; stage + 1 < pp_size_; ++stage) {
            const size_t next_layer = boundaries[stage + 1];
            stage_boundary_needs_topk_.push_back(
                next_layer < indexer_types.size()
                && indexer_types.at(next_layer).get<std::string>() == "shared");
        }
        if (is_first_pp_stage()) {
            embed_tokens_ = this->bind_child("embed_tokens", std::make_shared<std::remove_reference_t<decltype(*embed_tokens_)>>(runtime, vocab_size, hidden_size, std::nullopt, dtype));
        }
        layers_.reserve(layer_end_ - layer_start_);
        for (size_t i = layer_start_; i < layer_end_; ++i) {
            layers_.push_back(this->bind_child("layers." + std::to_string(i), std::make_shared<GlmDecoder>(runtime, model_config, i, rank_info, attention_backend, ep_config)));
        }
        if (is_last_pp_stage()) {
            norm_ = this->bind_child("norm", std::make_shared<std::remove_reference_t<decltype(*norm_)>>(runtime, hidden_size, rms_norm_eps, dtype));
        }
        use_dsa_ = glm_config_uses_dsa(model_config);
        index_topk_ = use_dsa_ ? model_config->get<size_t>("index_topk") : 0;
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor GlmModel::forward(const infinilm::InfinilmModel::Input &input,
                                            infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto input_ids = input.input_ids.value();
    auto positions = input.position_ids.value();
    infinilm::runtime::Tensor hidden_states;
    infinilm::runtime::Tensor residual;
    if (use_dsa_) {
        prepare_dsa_forward_(runtime, input, forward_context);
    }
    const bool dump_model = debug::begin_prefill_dump(runtime, positions->numel());
    if (is_first_pp_stage()) {
        hidden_states = embed_tokens_->forward(runtime, input_ids);
        if (dump_model) {
            debug::dump_tensor(runtime, hidden_states, "embed");
        }
    } else {
        transfer_pipeline_state_(pp_stage_ - 1, positions->numel(), hidden_states, residual,
                                 stage_boundary_needs_topk_[pp_stage_ - 1],
                                 forward_context, runtime);
    }
    for (const auto &layer : layers_) {
        layer->forward(positions, hidden_states, residual, forward_context);
    }
    if (!is_last_pp_stage()) {
        transfer_pipeline_state_(pp_stage_, hidden_states->size(1), hidden_states, residual,
                                 stage_boundary_needs_topk_[pp_stage_],
                                 forward_context, runtime);
        return hidden_states;
    }
    norm_->forward_inplace(runtime, hidden_states, residual);
    if (dump_model) {
        debug::dump_tensor(runtime, hidden_states, "final");
    }
    return hidden_states;
}

void GlmModel::begin_pipeline_batch() const {
    pipeline_send_lifetimes_.clear();
}

void GlmModel::transfer_pipeline_state_(size_t source_stage,
                                        size_t num_tokens,
                                        infinilm::runtime::Tensor &hidden_states,
                                        infinilm::runtime::Tensor &residual,
                                        bool transfer_indexer_state,
                                        infinilm::global_state::ForwardContext &forward_context,
                                        infinilm::runtime::Runtime &runtime) const {
    if (pp_size_ == 1) {
        return;
    }
    if (world_comm_ == nullptr) {
        throw std::runtime_error("GLM pipeline stage requires a PP communicator");
    }
    const bool is_source = pp_stage_ == source_stage;
    const bool is_destination = pp_stage_ == source_stage + 1;
    if (!is_source && !is_destination) {
        return;
    }
    if (is_source) {
        if (!hidden_states || hidden_states->ndim() != 3
            || hidden_states->size(2) != hidden_size_) {
            throw std::runtime_error("GLM pipeline hidden state has an invalid shape");
        }
        if (!residual || residual->shape() != hidden_states->shape()) {
            throw std::runtime_error("GLM pipeline residual state is unavailable");
        }
    } else {
        hidden_states = infinilm::runtime::Tensor::empty(
            runtime, {1, num_tokens, hidden_size_}, dtype_);
        residual = infinilm::runtime::Tensor::empty(
            runtime, hidden_states->shape(), dtype_);
    }

    std::vector<infinilm::runtime::Tensor> pipeline_state{hidden_states, residual};
    if (transfer_indexer_state) {
        if (!forward_context.dsa_topk_indices.has_value()) {
            throw std::runtime_error("GLM pipeline indexer state is unavailable");
        }
        pipeline_state.push_back(forward_context.dsa_topk_indices.value());
    }
    if (runtime.isGraphRecording()
        && std::getenv("INFINILM_EXPERIMENTAL_PP_GRAPH_RETAIN_PIPELINE") != nullptr) {
        graph_pipeline_lifetimes_.insert(
            graph_pipeline_lifetimes_.end(),
            pipeline_state.begin(), pipeline_state.end());
    }

    const int source_rank = static_cast<int>(source_stage * tp_size_ + tp_rank_);
    const int destination_rank = static_cast<int>((source_stage + 1) * tp_size_ + tp_rank_);
    if (is_source) {
        for (const auto &tensor : pipeline_state) {
            infinilm::engine::distributed::send(runtime, tensor, destination_rank, world_comm_);
        }
        pipeline_send_lifetimes_.insert(
            pipeline_send_lifetimes_.end(),
            pipeline_state.begin(), pipeline_state.end());
    } else {
        for (auto &tensor : pipeline_state) {
            infinilm::engine::distributed::recv_(runtime, tensor, source_rank, world_comm_);
        }
        if (transfer_indexer_state) {
            forward_context.dsa_topk_indices = pipeline_state.back();
        }
        if (!runtime.isGraphRecording()) {
            runtime.syncStream();
        }
    }
}

void GlmModel::prepare_dsa_forward_(infinilm::runtime::Runtime &runtime,
                                    const infinilm::InfinilmModel::Input &input,
                                    infinilm::global_state::ForwardContext &forward_context) const {
    runtime.assertOwnerThread();
    if (!input.input_ids.has_value()) {
        throw std::runtime_error("GlmModel: DSA requires input ids");
    }
    const size_t num_tokens = input.input_ids.value()->numel();
    const size_t index_topk = index_topk_;
    auto topk_indices = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens, index_topk}, infinilm::runtime::DataType::kInt32);
    // The decode top-k selector leaves one slot per row untouched and relies on the
    // caller pre-filling the buffer with -1. Submit the init as a recorded operator so
    // it is re-executed on every PP-graph replay; a one-shot host memcpy would leave a
    // stale valid index behind after the first replay.
    infinilm::execution::submit<infini::ops::Fill>(
        runtime, infini::ops::Fill::DefaultConfig(runtime.device().type()),
        topk_indices, -1.0, topk_indices);
    forward_context.dsa_topk_indices = topk_indices;

    if (!input.input_offsets.has_value() || !input.total_sequence_lengths.has_value()) {
        throw std::runtime_error("GlmModel: DSA requires paged attention metadata");
    }
    const auto &total = input.total_sequence_lengths.value();
    const auto &offsets = input.input_offsets.value();
    const size_t num_requests = total->numel();
    std::vector<std::int32_t> request_ids(num_tokens);
    if (num_tokens == num_requests) {
        for (size_t i = 0; i < num_tokens; ++i) {
            request_ids[i] = static_cast<std::int32_t>(i);
        }
    } else {
        const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
        auto offsets_cpu = offsets->to(runtime, cpu);
        runtime.syncStream();
        if (offsets_cpu->dtype() != infinilm::runtime::DataType::kInt32
            || offsets_cpu->numel() < static_cast<std::int64_t>(num_requests + 1)) {
            throw std::runtime_error("GlmModel: DSA requires int32 input_offsets");
        }
        const auto *offset_values = reinterpret_cast<const std::int32_t *>(offsets_cpu->data());
        size_t request = 0;
        for (size_t token = 0; token < num_tokens; ++token) {
            while (request + 1 < num_requests
                   && token >= static_cast<size_t>(offset_values[request + 1])) {
                ++request;
            }
            request_ids[token] = static_cast<std::int32_t>(request);
        }
    }
    if (num_tokens == num_requests) {
        // Decode: request ids are the identity. Reuse one device tensor per token count so
        // graph recording never captures a host->device copy from a temporary buffer.
        auto &cached = decode_request_ids_cache_[num_tokens];
        if (!cached || cached->device() != runtime.device()) {
            cached = infinilm::runtime::Tensor::empty(
                runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
            runtime.memcpyH2D(cached->data(), request_ids.data(),
                              request_ids.size() * sizeof(std::int32_t), false);
            runtime.syncStream();
        }
        forward_context.dsa_request_ids = cached;
    } else {
        auto request_ids_tensor = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(request_ids_tensor->data(), request_ids.data(),
                          request_ids.size() * sizeof(std::int32_t), false);
        forward_context.dsa_request_ids = request_ids_tensor;
    }

    if (num_tokens != num_requests) {
        if (!input.position_ids.has_value()) {
            throw std::runtime_error("GlmModel: DSA prefill requires position ids");
        }
        const auto &positions = input.position_ids.value();
        const auto positions_device = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
        auto positions_cpu = positions->to(runtime, positions_device);
        runtime.syncStream();
        if (positions_cpu->dtype() != infinilm::runtime::DataType::kInt64
            || positions_cpu->numel() < static_cast<std::int64_t>(num_tokens)) {
            throw std::runtime_error("GlmModel: DSA prefill requires int64 position ids");
        }
        const auto *position_values = reinterpret_cast<const std::int64_t *>(positions_cpu->data());
        std::vector<std::int32_t> cu_ks(num_tokens, 0);
        std::vector<std::int32_t> cu_ke(num_tokens);
        for (size_t token = 0; token < num_tokens; ++token) {
            cu_ke[token] = static_cast<std::int32_t>(position_values[token] + 1);
        }
        auto cu_ks_tensor = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
        auto cu_ke_tensor = infinilm::runtime::Tensor::empty(
            runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(cu_ks_tensor->data(), cu_ks.data(),
                          cu_ks.size() * sizeof(std::int32_t), false);
        runtime.memcpyH2D(cu_ke_tensor->data(), cu_ke.data(),
                          cu_ke.size() * sizeof(std::int32_t), false);
        runtime.syncStream();
        forward_context.dsa_cu_seqlen_ks = cu_ks_tensor;
        forward_context.dsa_cu_seqlen_ke = cu_ke_tensor;
    }
}

// ------------------------------------------------------------------ causal lm
GlmForCausalLM::GlmForCausalLM(infinilm::runtime::Runtime &runtime, std::shared_ptr<infinilm::config::ModelConfig> model_config,
                               const engine::distributed::RankInfo &rank_info, backends::AttentionBackend attention_backend,
                               const layers::moe::EPConfig &ep_config, bool /*use_mla*/) {
    models::validate_runtime_construction(model_config, runtime, rank_info);
    try {
        model_config_ = model_config;
        pp_size_ = static_cast<size_t>(rank_info.pp_size);
        pp_stage_ = static_cast<size_t>(rank_info.pp_stage);
        tp_size_ = static_cast<size_t>(rank_info.tp_size);
        tp_comm_ = rank_info.comm;
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const size_t vocab_size = model_config->get<size_t>("vocab_size");
        shard_lm_head_ = tp_size_ > 1 && tp_comm_ != nullptr && (vocab_size % tp_size_ == 0);
        model_ = this->bind_child("model", std::make_shared<GlmModel>(runtime, model_config, rank_info, attention_backend, ep_config));
        if (is_last_pp_stage()) {
            lm_head_ = this->bind_child(
                "lm_head",
                std::make_shared<std::remove_reference_t<decltype(*lm_head_)>>(
                    runtime, hidden_size, vocab_size, false, dtype,
                    shard_lm_head_ ? static_cast<infinilm::runtime::Size>(rank_info.tp_rank) : 0,
                    shard_lm_head_ ? static_cast<infinilm::runtime::Size>(tp_size_) : 1));
            int32_t shift_value = -1;
            infinilm::runtime::Tensor shift_host = infinilm::runtime::Tensor::from_blob(
                &shift_value, {1}, infinilm::runtime::DataType::kInt32,
                infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu});
            last_token_shift_ = infinilm::runtime::Tensor::empty(
                runtime, {1}, infinilm::runtime::DataType::kInt32);
            last_token_shift_->copy_from(runtime, shift_host);
        }
        if (runtime.device().type() != infinilm::runtime::Device::Type::kCpu) {
            runtime.syncStream();
        }
    } catch (...) {
        try {
            runtime.syncStream();
        } catch (...) { std::terminate(); }
        throw;
    }
}

bool GlmForCausalLM::supports_kv_only_prepare() const {
    return true;
}

infinilm::InfinilmModel::Output GlmForCausalLM::forward(
    const infinilm::InfinilmModel::Input &input, infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();

    auto select_logits_input = [&](const infinilm::runtime::Tensor &hidden_states,
                                   const infinilm::InfinilmModel::Input &batch_input) {
        auto lm_head_input = hidden_states;
        if (!batch_input.sample_all_positions && batch_input.input_offsets.has_value()) {
            const size_t num_requests = batch_input.input_offsets.value()->numel() - 1;
            const bool is_packed_prefill = hidden_states->ndim() == 3
                                        && hidden_states->size(0) == 1
                                        && hidden_states->size(1) > num_requests;
            if (is_packed_prefill) {
                if (num_requests == 1) {
                    lm_head_input = hidden_states->narrow({{1, hidden_states->size(1) - 1, 1}})->contiguous(runtime);
                } else {
                    auto end_offsets = batch_input.input_offsets.value()->narrow(
                        {{0, 1, num_requests}});
                    auto last_token_positions = infinilm::runtime::Tensor::empty(
                        runtime, end_offsets->shape(), end_offsets->dtype());
                    infinilm::execution::submit<infini::ops::Add>(
                        runtime, infini::ops::Add::DefaultConfig(runtime.device().type()),
                        end_offsets, last_token_shift_, last_token_positions);
                    INFINILM_TRACE_OP(Add, last_token_positions);
                    auto packed_hidden = hidden_states->view(
                        {hidden_states->size(1), hidden_states->size(2)});
                    auto gathered_hidden = infinilm::runtime::Tensor::empty(
                        runtime, {num_requests, hidden_states->size(2)}, packed_hidden->dtype());
                    infinilm::execution::submit<infini::ops::Embedding>(
                        runtime, infini::ops::Embedding::DefaultConfig(runtime.device().type()),
                        last_token_positions, packed_hidden, gathered_hidden);
                    INFINILM_TRACE_OP(Embedding, gathered_hidden);
                    lm_head_input = gathered_hidden->view(
                        {1, num_requests, hidden_states->size(2)});
                }
            }
        }
        return lm_head_input;
    };

    auto run_lm_head = [&](infinilm::runtime::Tensor lm_head_input) -> infinilm::InfinilmModel::Output {
        auto local_logits = lm_head_->forward(runtime, lm_head_input);
        if (!shard_lm_head_) {
            return {local_logits};
        }
        const size_t b0 = local_logits->size(0);
        const size_t b1 = local_logits->size(1);
        const size_t local_vocab = local_logits->size(2);
        auto gathered = infinilm::runtime::Tensor::empty(
            runtime, {tp_size_, b0, b1, local_vocab}, local_logits->dtype());
        infinilm::engine::distributed::allgather_(runtime, gathered, local_logits, tp_comm_);
        auto logits = (b0 * b1 == 1)
                        ? gathered->view({b0, b1, tp_size_ * local_vocab})
                        : gathered->permute({1, 2, 0, 3})->contiguous(runtime)->view({b0, b1, tp_size_ * local_vocab});
        return {logits};
    };

    model_->begin_pipeline_batch();
    const size_t num_requests = input.total_sequence_lengths.has_value()
                                  ? static_cast<size_t>(input.total_sequence_lengths.value()->numel())
                                  : 1;
    const size_t num_tokens = input.position_ids.has_value()
                                ? static_cast<size_t>(input.position_ids.value()->numel())
                                : 0;
    const bool decode_batch = num_tokens == num_requests;
    static const size_t prefill_mb_tokens = [] {
        const char *raw = std::getenv("INFINILM_GLM_PREFILL_MICROBATCH_TOKENS");
        if (!raw || raw[0] == '\0') {
            return size_t{1024};
        }
        const long v = std::atol(raw);
        return v > 0 ? static_cast<size_t>(v) : size_t{0};
    }();
    const bool use_prefill_microbatch = pp_size_ > 1 && num_requests > 1 && !decode_batch && !input.sample_all_positions
                                     && !runtime.isGraphRecording() && prefill_mb_tokens > 0
                                     && input.input_ids.has_value() && input.position_ids.has_value()
                                     && input.input_offsets.has_value() && input.cu_seqlens.has_value()
                                     && input.block_tables.has_value() && input.slot_mapping.has_value();

    if (!use_prefill_microbatch) {
        auto hidden_states = model_->forward(input, forward_context);
        if (!is_last_pp_stage()) {
            return {infinilm::runtime::Tensor(), hidden_states};
        }
        return run_lm_head(select_logits_input(hidden_states, input));
    }

    const auto cpu = infinilm::runtime::Device{infinilm::runtime::Device::Type::kCpu};
    auto offsets_cpu = input.input_offsets.value()->to(runtime, cpu);
    auto cu_seqlens_cpu = input.cu_seqlens.value()->to(runtime, cpu);
    runtime.syncStream();
    const auto *input_offsets = reinterpret_cast<const std::int32_t *>(offsets_cpu->data());
    const auto *cu_seqlens = reinterpret_cast<const std::int32_t *>(cu_seqlens_cpu->data());

    const auto full_attn_metadata = forward_context.attn_metadata;
    infinilm::runtime::Tensor output_hidden;
    infinilm::runtime::Tensor local_output;

    auto upload_i32 = [&](const std::vector<std::int32_t> &vec) {
        auto t = infinilm::runtime::Tensor::empty(runtime, {vec.size()}, infinilm::runtime::DataType::kInt32);
        runtime.memcpyH2D(t->data(), vec.data(), vec.size() * sizeof(std::int32_t), false);
        return t;
    };

    try {
        size_t request_begin = 0;
        while (request_begin < num_requests) {
            size_t request_end = request_begin;
            while (request_end < num_requests) {
                const size_t candidate_tokens = static_cast<size_t>(
                    input_offsets[request_end + 1] - input_offsets[request_begin]);
                if (request_end > request_begin && candidate_tokens > prefill_mb_tokens) {
                    break;
                }
                ++request_end;
                if (candidate_tokens >= prefill_mb_tokens) {
                    break;
                }
            }

            const size_t micro_requests = request_end - request_begin;
            const size_t token_start = static_cast<size_t>(input_offsets[request_begin]);
            const size_t token_end = static_cast<size_t>(input_offsets[request_end]);
            const size_t token_count = token_end - token_start;
            std::vector<std::int32_t> micro_input_offsets(micro_requests + 1);
            std::vector<std::int32_t> micro_cu_seqlens(micro_requests + 1);
            for (size_t local_req = 0; local_req < micro_requests; ++local_req) {
                const size_t global_req = request_begin + local_req;
                micro_input_offsets[local_req] = input_offsets[global_req] - input_offsets[request_begin];
                micro_cu_seqlens[local_req] = cu_seqlens[global_req] - cu_seqlens[request_begin];
            }
            micro_input_offsets[micro_requests] = static_cast<std::int32_t>(token_count);
            micro_cu_seqlens[micro_requests] = cu_seqlens[request_end] - cu_seqlens[request_begin];

            infinilm::InfinilmModel::Input micro = input;
            micro.input_ids = input.input_ids.value()->narrow({{1, token_start, token_count}});
            micro.position_ids = input.position_ids.value()->ndim() == 1
                                   ? input.position_ids.value()->narrow({{0, token_start, token_count}})
                                   : input.position_ids.value()->narrow({{1, token_start, token_count}});
            if (input.past_sequence_lengths.has_value()) {
                micro.past_sequence_lengths = input.past_sequence_lengths.value()->narrow(
                    {{0, request_begin, micro_requests}});
            }
            micro.total_sequence_lengths = input.total_sequence_lengths.value()->narrow(
                {{0, request_begin, micro_requests}});
            micro.block_tables = input.block_tables.value()->narrow(
                {{0, request_begin, micro_requests}});
            micro.slot_mapping = input.slot_mapping.value()->narrow(
                {{0, token_start, token_count}});
            micro.input_offsets = upload_i32(micro_input_offsets);
            micro.cu_seqlens = upload_i32(micro_cu_seqlens);
            runtime.syncStream();

            forward_context.attn_metadata = full_attn_metadata;
            forward_context.attn_metadata.past_sequence_lengths = micro.past_sequence_lengths;
            forward_context.attn_metadata.total_sequence_lengths = micro.total_sequence_lengths;
            forward_context.attn_metadata.input_offsets = micro.input_offsets;
            forward_context.attn_metadata.cu_seqlens = micro.cu_seqlens;
            forward_context.attn_metadata.block_tables = micro.block_tables;
            forward_context.attn_metadata.slot_mapping = micro.slot_mapping;

            auto x = model_->forward(micro, forward_context);
            local_output = x;
            if (is_last_pp_stage()) {
                auto selected = select_logits_input(x, micro);
                if (!output_hidden) {
                    output_hidden = infinilm::runtime::Tensor::empty(
                        runtime, {1, num_requests, selected->size(2)}, selected->dtype());
                }
                output_hidden->narrow({{1, request_begin, micro_requests}})->copy_from(runtime, selected);
            }
            request_begin = request_end;
        }
    } catch (...) {
        forward_context.attn_metadata = full_attn_metadata;
        throw;
    }
    forward_context.attn_metadata = full_attn_metadata;
    if (!is_last_pp_stage()) {
        return {infinilm::runtime::Tensor(), local_output};
    }
    return run_lm_head(output_hidden);
}

void GlmForCausalLM::reset_cache(const cache::CacheConfig *cache_config,
                                 global_state::ForwardContext &forward_context,
                                 backends::AttentionBackend attention_backend,
                                 const engine::distributed::RankInfo &rank) {
    cache::validate_backend_cache_config(cache_config, attention_backend);
    if (cache_config == nullptr) {
        InfinilmModel::reset_cache(cache_config, forward_context, attention_backend, rank);
        return;
    }
    forward_context.dsa_topk_indices.reset();
    forward_context.dsa_request_ids.reset();
    forward_context.mla_fp8_cache_vec.clear();
    forward_context.indexer_cache_vec.clear();
    forward_context.mla_vendor_cache_vec.clear();
    auto &runtime = forward_context.require_runtime();
    cache::validate_cache_runtime(runtime, rank);
    cache_config_ = cache_config->unique_copy();
    auto &kv_cache_vec = forward_context.kv_cache_vec;
    kv_cache_vec.clear();
    if (glm_config_uses_dsa(model_config_)) {
        if (attention_backend == backends::AttentionBackend::STATIC_ATTN) {
            throw std::runtime_error("GLM DSA requires paged attention");
        }
        auto caches = glm_dsa_allocate_cache_tensors(runtime, rank, cache_config, model_config_);
        forward_context.mla_fp8_cache_vec = std::move(caches.mla_fp8);
        forward_context.mla_vendor_cache_vec = std::move(caches.mla_vendor);
        forward_context.indexer_cache_vec = std::move(caches.indexer);
        return;
    }
    // Without DSA, GLM MLA shares the DeepSeek V2 latent-cache geometry:
    // k = kv_lora_rank + qk_rope_head_dim, v = kv_lora_rank.
    kv_cache_vec = models::deepseek_v2::deepseek_v2_allocate_kv_cache_tensors(runtime, rank, cache_config, model_config_, attention_backend);
}

// ------------------------------------------------------------------ config
std::shared_ptr<infinilm::config::ModelConfig> create_glm_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("GLM requires configuration");
    }
    if (model_config->get<std::string>("model_type") != "glm_moe_dsa") {
        throw std::runtime_error("create_glm_config: model_type is not glm_moe_dsa");
    }
    for (const char *key : {"hidden_size", "vocab_size", "num_attention_heads", "q_lora_rank", "kv_lora_rank",
                            "qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim", "moe_intermediate_size",
                            "max_position_embeddings"}) {
        if (model_config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument(std::string("GLM requires positive ") + key);
        }
    }
    const double rms_norm_eps = model_config->get<double>("rms_norm_eps");
    if (model_config->get<int64_t>("num_hidden_layers") < 0 || !std::isfinite(rms_norm_eps) || rms_norm_eps <= 0.0) {
        throw std::invalid_argument("GLM layer count or norm epsilon is invalid");
    }
    auto &json = model_config->get_config_json();
    const size_t nope = json.at("qk_nope_head_dim").get<size_t>();
    const size_t rope = json.at("qk_rope_head_dim").get<size_t>();
    if (rope % 2) {
        throw std::invalid_argument("GLM RoPE geometry is invalid");
    }
    const size_t q_head_dim = nope + rope;
    json["head_dim"] = q_head_dim;
    if (!json.contains("rope_theta") && json.contains("rope_parameters")) {
        json["rope_theta"] = json.at("rope_parameters").value("rope_theta", 10000.0);
    }
    json["partial_rotary_factor"] = static_cast<double>(rope) / static_cast<double>(q_head_dim);
    json["num_experts"] = json.value("n_routed_experts", 0);
    json["mlp_bias"] = false;
    if (!json.contains("attention_output_bias")) {
        json["attention_output_bias"] = json.value("attention_bias", false);
    }
    if (!json.contains("dtype") && json.contains("torch_dtype")) {
        json["dtype"] = json["torch_dtype"];
    }
    // GLM checkpoints carry W8A8 dense/attention weights and int4-packed routed
    // experts; the experts are consumed by GlmW4A8Experts directly, so the
    // global scheme is the dense W8A8 one.
    json["quantization_config"] = {{"quant_method", "glm_w8a8"}};
    model_config->set_rope_algo(infinilm::layers::RoPE::Algo::GPT_J);
    if (json.contains("index_topk")) {
        const size_t index_n_heads = json.at("index_n_heads").get<size_t>();
        const size_t index_head_dim = json.at("index_head_dim").get<size_t>();
        const size_t index_topk = json.at("index_topk").get<size_t>();
        if (!index_n_heads || !index_head_dim || !index_topk) {
            throw std::invalid_argument("GLM DSA indexer dimensions are invalid");
        }
    }
    const size_t routed = model_config->get_or<size_t>("n_routed_experts", 0);
    if (routed) {
        const size_t topk = model_config->get<size_t>("num_experts_per_tok");
        if (!topk || topk > routed) {
            throw std::invalid_argument("GLM expert/topk dimensions are invalid");
        }
    }
    return model_config;
}

} // namespace infinilm::models::glm_moe_dsa

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    glm_moe_dsa,
    infinilm::models::glm_moe_dsa::GlmForCausalLM,
    infinilm::models::glm_moe_dsa::create_glm_config);
} // namespace
