#include "gemma4_config.hpp"
#include "../models_registry.hpp"
#include <stdexcept>

namespace infinilm::models::gemma4 {

// 对齐 HF modeling_gemma4.py：KV 共享层复用共享起点之前最后一个同 layer_type 层的 KV 状态
size_t Gemma4TextConfig::kv_source_layer(size_t layer_idx) const {
    if (!is_kv_shared(layer_idx)) {
        return layer_idx;
    }
    const size_t limit = first_kv_shared_layer_idx();
    const std::string &target_type = layer_types.at(layer_idx);
    for (size_t i = limit; i > 0; --i) {
        if (layer_types.at(i - 1) == target_type) {
            return i - 1;
        }
    }
    throw std::invalid_argument("No non-shared source layer found for KV-shared layer " + std::to_string(layer_idx));
}

namespace {

Gemma4RopeParams parse_rope_params(const nlohmann::json &rope_json, const char *key,
                                   double default_theta, double default_factor) {
    Gemma4RopeParams params;
    params.rope_theta = default_theta;
    params.partial_rotary_factor = default_factor;
    if (rope_json.is_object() && rope_json.contains(key) && rope_json[key].is_object()) {
        const auto &obj = rope_json[key];
        params.rope_type = obj.value("rope_type", std::string("default"));
        params.rope_theta = obj.value("rope_theta", default_theta);
        params.partial_rotary_factor = obj.value("partial_rotary_factor", default_factor);
    }
    return params;
}

size_t read_nullable_size(const nlohmann::json &j, const char *key, size_t fallback) {
    if (!j.contains(key) || j[key].is_null()) {
        return fallback;
    }
    return j[key].get<size_t>();
}

} // namespace

// 从 config.json 一次性解析全家族差异开关，严禁在模型代码中按型号硬编码分支
Gemma4Config Gemma4Config::from_model_config(const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4Config requires non-null ModelConfig");
    }
    const auto &root = model_config->get_config_json();
    if (!root.contains("text_config") || !root["text_config"].is_object()) {
        throw std::invalid_argument("Gemma4 config requires 'text_config' object");
    }

    Gemma4Config out;
    out.boi_token_id = root.value("boi_token_id", int64_t(255999));
    out.boa_token_id = root.value("boa_token_id", int64_t(256000));
    out.image_token_id = root.value("image_token_id", int64_t(258880));
    out.audio_token_id = root.value("audio_token_id", int64_t(258881));
    out.eoi_token_id = root.value("eoi_token_id", int64_t(258882));
    out.eoa_token_id = root.value("eoa_token_id", int64_t(258883));
    out.video_token_id = root.value("video_token_id", int64_t(258884));
    out.vision_soft_tokens_per_image = root.value("vision_soft_tokens_per_image", size_t(280));
    out.tie_word_embeddings = root.value("tie_word_embeddings", true);

    const auto &tc = root["text_config"];
    out.text.vocab_size = tc.at("vocab_size").get<size_t>();
    out.text.vocab_size_per_layer_input = tc.value("vocab_size_per_layer_input", out.text.vocab_size);
    out.text.hidden_size = tc.at("hidden_size").get<size_t>();
    out.text.intermediate_size = tc.at("intermediate_size").get<size_t>();
    out.text.num_hidden_layers = tc.at("num_hidden_layers").get<size_t>();
    out.text.num_attention_heads = tc.at("num_attention_heads").get<size_t>();
    out.text.num_key_value_heads = tc.at("num_key_value_heads").get<size_t>();
    out.text.num_global_key_value_heads = read_nullable_size(tc, "num_global_key_value_heads", 0);
    out.text.head_dim = tc.value("head_dim", size_t(256));
    out.text.global_head_dim = tc.value("global_head_dim", size_t(512));
    out.text.sliding_window = tc.value("sliding_window", size_t(512));
    out.text.num_kv_shared_layers = read_nullable_size(tc, "num_kv_shared_layers", 0);
    out.text.max_position_embeddings = tc.value("max_position_embeddings", size_t(131072));
    out.text.hidden_size_per_layer_input = read_nullable_size(tc, "hidden_size_per_layer_input", 0);
    out.text.attention_bias = tc.value("attention_bias", false);
    out.text.attention_k_eq_v = tc.value("attention_k_eq_v", false);
    out.text.tie_word_embeddings = tc.value("tie_word_embeddings", out.tie_word_embeddings);
    out.text.use_double_wide_mlp = tc.value("use_double_wide_mlp", false);
    out.text.enable_moe_block = tc.value("enable_moe_block", false);
    out.text.num_experts = read_nullable_size(tc, "num_experts", 0);
    out.text.top_k_experts = read_nullable_size(tc, "top_k_experts", 0);
    out.text.moe_intermediate_size = read_nullable_size(tc, "moe_intermediate_size", 0);
    out.text.rms_norm_eps = tc.value("rms_norm_eps", 1e-6);
    out.text.final_logit_softcapping = tc.value("final_logit_softcapping", 30.0);
    out.text.hidden_activation = tc.value("hidden_activation", std::string("gelu_pytorch_tanh"));
    if (tc.contains("use_bidirectional_attention") && tc["use_bidirectional_attention"].is_string()) {
        out.text.use_bidirectional_attention = tc["use_bidirectional_attention"].get<std::string>();
    }
    if (!tc.contains("layer_types") || !tc["layer_types"].is_array()
        || tc["layer_types"].size() != out.text.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 text_config requires layer_types array matching num_hidden_layers");
    }
    out.text.layer_types = tc["layer_types"].get<std::vector<std::string>>();
    if (tc.contains("rope_parameters")) {
        out.text.rope_sliding = parse_rope_params(tc["rope_parameters"], "sliding_attention", 10000.0, 1.0);
        out.text.rope_full = parse_rope_params(tc["rope_parameters"], "full_attention", 1000000.0, 0.25);
    }

    if (out.text.enable_moe_block && (out.text.num_experts == 0 || out.text.top_k_experts == 0 || out.text.moe_intermediate_size == 0)) {
        throw std::invalid_argument("Gemma4 MoE enabled but num_experts/top_k_experts/moe_intermediate_size invalid");
    }

    if (root.contains("vision_config") && root["vision_config"].is_object()) {
        const auto &vc = root["vision_config"];
        out.vision.enabled = true;
        out.vision.num_hidden_layers = vc.at("num_hidden_layers").get<size_t>();
        out.vision.hidden_size = vc.at("hidden_size").get<size_t>();
        out.vision.intermediate_size = vc.at("intermediate_size").get<size_t>();
        out.vision.num_attention_heads = vc.at("num_attention_heads").get<size_t>();
        out.vision.num_key_value_heads = vc.value("num_key_value_heads", out.vision.num_attention_heads);
        out.vision.head_dim = vc.value("head_dim", size_t(64));
        out.vision.patch_size = vc.value("patch_size", size_t(16));
        out.vision.pooling_kernel_size = vc.value("pooling_kernel_size", size_t(3));
        out.vision.default_output_length = vc.value("default_output_length", size_t(280));
        out.vision.position_embedding_size = vc.value("position_embedding_size", size_t(10240));
        out.vision.rms_norm_eps = vc.value("rms_norm_eps", 1e-6);
        out.vision.use_clipped_linears = vc.value("use_clipped_linears", false);
        out.vision.standardize = vc.value("standardize", false);
        if (vc.contains("rope_parameters") && vc["rope_parameters"].is_object()) {
            out.vision.rope_theta = vc["rope_parameters"].value("rope_theta", 100.0);
        }
    }

    if (root.contains("audio_config") && root["audio_config"].is_object()) {
        const auto &ac = root["audio_config"];
        out.audio.enabled = true;
        out.audio.num_hidden_layers = ac.at("num_hidden_layers").get<size_t>();
        out.audio.hidden_size = ac.at("hidden_size").get<size_t>();
        out.audio.num_attention_heads = ac.at("num_attention_heads").get<size_t>();
        out.audio.output_proj_dims = ac.at("output_proj_dims").get<size_t>();
        out.audio.conv_kernel_size = ac.value("conv_kernel_size", size_t(5));
        if (ac.contains("subsampling_conv_channels") && ac["subsampling_conv_channels"].is_array()) {
            out.audio.subsampling_conv_channels = ac["subsampling_conv_channels"].get<std::vector<size_t>>();
        }
        out.audio.attention_chunk_size = ac.value("attention_chunk_size", size_t(12));
        out.audio.attention_context_left = ac.value("attention_context_left", size_t(13));
        out.audio.attention_context_right = ac.value("attention_context_right", size_t(0));
        out.audio.attention_logit_cap = ac.value("attention_logit_cap", 50.0);
        out.audio.residual_weight = ac.value("residual_weight", 0.5);
        out.audio.rms_norm_eps = ac.value("rms_norm_eps", 1e-6);
        out.audio.use_clipped_linears = ac.value("use_clipped_linears", true);
    }

    return out;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config || model_config->get<std::string>("model_type") != "gemma4_text") {
        throw std::invalid_argument("Gemma4 text requires model_type == gemma4_text");
    }
    auto &text = model_config->get_config_json();
    if (!text.contains("rope_theta")) {
        text["rope_theta"] = 10000.0;
    }
    models::validate_dense_construction_metadata(model_config, "Gemma4 text");
    return model_config;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config || model_config->get<std::string>("model_type") != "gemma4") {
        throw std::invalid_argument("Gemma4 requires model_type == gemma4");
    }
    auto &root = model_config->get_config_json();
    if (!root.contains("text_config") || !root["text_config"].is_object()) {
        throw std::invalid_argument("Gemma4 config requires 'text_config'");
    }
    auto text_cfg = std::make_shared<infinilm::config::ModelConfig>(root["text_config"]);
    create_gemma4_text_model_config(text_cfg);
    root["text_config"] = text_cfg->get_config_json();
    if (!root.contains("torch_dtype") && root.contains("dtype")) {
        root["torch_dtype"] = root["dtype"];
    }
    return model_config;
}

} // namespace infinilm::models::gemma4
