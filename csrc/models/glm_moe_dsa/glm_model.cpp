#include "glm_model.hpp"
#include "../../backends/attention_backends.hpp"
#include "../../cache/cache.hpp"
#include "../deepseek_v2/deepseek_v2_for_causal_lm.hpp"
#include "../models_registry.hpp"
#include "runtime/runtime.hpp"
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::glm_moe_dsa {

namespace {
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
} // namespace

// ------------------------------------------------------------------ decoder
GlmDecoder::GlmDecoder(infinilm::runtime::Runtime &runtime,
                       std::shared_ptr<infinilm::config::ModelConfig> model_config,
                       size_t layer_idx, const engine::distributed::RankInfo &rank_info,
                       backends::AttentionBackend attention_backend, const layers::moe::EPConfig &ep_config) {
    runtime.assertOwnerThread();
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
        try { runtime.syncStream(); } catch (...) { std::terminate(); }
        throw;
    }
}

std::tuple<infinilm::runtime::Tensor, infinilm::runtime::Tensor>
GlmDecoder::forward(const infinilm::runtime::Tensor &positions, infinilm::runtime::Tensor &hidden_states,
                    infinilm::runtime::Tensor &residual, infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    input_layernorm_->forward_inplace(runtime, hidden_states, residual);
    hidden_states = self_attn_->forward(positions, hidden_states, forward_context);
    post_attention_layernorm_->forward_inplace(runtime, hidden_states, residual);
    if (use_moe_) {
        const size_t num_tokens = hidden_states->size(0) * hidden_states->size(1);
        hidden_states = moe_mlp_->forward(runtime, hidden_states, is_decode_batch_(forward_context, num_tokens));
    } else {
        hidden_states = dense_mlp_->forward(runtime, hidden_states);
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
        embed_tokens_ = this->bind_child("embed_tokens", std::make_shared<std::remove_reference_t<decltype(*embed_tokens_)>>(runtime, vocab_size, hidden_size, std::nullopt, dtype));
        layers_.reserve(num_hidden_layers);
        for (size_t i = 0; i < num_hidden_layers; ++i) {
            layers_.push_back(std::make_shared<GlmDecoder>(runtime, model_config, i, rank_info, attention_backend, ep_config));
            this->bind_child("layers." + std::to_string(i), layers_.back());
        }
        norm_ = this->bind_child("norm", std::make_shared<std::remove_reference_t<decltype(*norm_)>>(runtime, hidden_size, rms_norm_eps, dtype));
        use_dsa_ = glm_config_uses_dsa(model_config);
        index_topk_ = use_dsa_ ? model_config->get<size_t>("index_topk") : 0;
    } catch (...) {
        try { runtime.syncStream(); } catch (...) { std::terminate(); }
        throw;
    }
}

infinilm::runtime::Tensor GlmModel::forward(const infinilm::InfinilmModel::Input &input,
                                            infinilm::global_state::ForwardContext &forward_context) const {
    auto &runtime = forward_context.require_runtime();
    runtime.assertOwnerThread();
    auto input_ids = input.input_ids.value();
    auto positions = input.position_ids.value();
    auto hidden_states = embed_tokens_->forward(runtime, input_ids);
    if (use_dsa_) {
        prepare_dsa_forward_(runtime, input, forward_context);
    }
    infinilm::runtime::Tensor residual;
    for (const auto &layer : layers_) {
        layer->forward(positions, hidden_states, residual, forward_context);
    }
    norm_->forward_inplace(runtime, hidden_states, residual);
    return hidden_states;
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
    std::vector<std::int32_t> topk_init(num_tokens * index_topk, -1);
    if (!topk_init.empty()) {
        runtime.memcpyH2D(topk_indices->data(), topk_init.data(),
                          topk_init.size() * sizeof(std::int32_t), false);
        runtime.syncStream();
    }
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
    auto request_ids_tensor = infinilm::runtime::Tensor::empty(
        runtime, {num_tokens}, infinilm::runtime::DataType::kInt32);
    runtime.memcpyH2D(request_ids_tensor->data(), request_ids.data(),
                      request_ids.size() * sizeof(std::int32_t), false);
    forward_context.dsa_request_ids = request_ids_tensor;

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
        const auto &dtype{model_config->get_dtype()};
        const size_t hidden_size = model_config->get<size_t>("hidden_size");
        const size_t vocab_size = model_config->get<size_t>("vocab_size");
        model_ = this->bind_child("model", std::make_shared<GlmModel>(runtime, model_config, rank_info, attention_backend, ep_config));
        lm_head_ = this->bind_child("lm_head", std::make_shared<std::remove_reference_t<decltype(*lm_head_)>>(runtime, hidden_size, vocab_size, false, dtype));
    } catch (...) {
        try { runtime.syncStream(); } catch (...) { std::terminate(); }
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
    auto hidden_states = model_->forward(input, forward_context);
    auto logits = lm_head_->forward(runtime, hidden_states);
    return {logits};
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
