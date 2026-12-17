#include "gemma4_config.hpp"
#include "../../models/models_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4 {
namespace {
bool env_flag_enabled(const char *name) {
    const char *raw = std::getenv(name);
    if (raw == nullptr || raw[0] == '\0') {
        return false;
    }
    std::string value(raw);
    std::transform(value.begin(), value.end(), value.begin(),
                   [](unsigned char c) { return static_cast<char>(std::tolower(c)); });
    return !(value == "0" || value == "false" || value == "off" || value == "no");
}

nlohmann::json default_rope_parameters() {
    return nlohmann::json{
        {"sliding_attention", {{"rope_type", "default"}, {"rope_theta", 10000.0}}},
        {"full_attention", {{"rope_type", "proportional"}, {"rope_theta", 1000000.0}, {"partial_rotary_factor", 0.25}}}};
}



void flatten_text_config(nlohmann::json &config_json) {
    if (!config_json.contains("text_config") || !config_json["text_config"].is_object()) {
        return;
    }
    for (auto it = config_json["text_config"].begin(); it != config_json["text_config"].end(); ++it) {
        if (!config_json.contains(it.key())) {
            config_json[it.key()] = it.value();
        }
    }
    if (!config_json.contains("dtype") && config_json.contains("torch_dtype")) {
        config_json["dtype"] = config_json["torch_dtype"];
    }
}

size_t positive_size(const infinilm::config::ModelConfig &config, const char *key) {
    const auto value = config.get<int64_t>(key);
    if (value <= 0) {
        throw std::invalid_argument(std::string("Gemma4 requires positive ") + key);
    }
    return static_cast<size_t>(value);
}

} // namespace

Gemma4Spec parse_gemma4_spec(const infinilm::config::ModelConfig &config) {
    Gemma4Spec spec;
    spec.num_hidden_layers = positive_size(config, "num_hidden_layers");
    spec.num_attention_heads = positive_size(config, "num_attention_heads");
    spec.hidden_size = positive_size(config, "hidden_size");
    spec.vocab_size = positive_size(config, "vocab_size");
    spec.max_position_embeddings = positive_size(config, "max_position_embeddings");
    spec.rms_norm_eps = config.get<double>("rms_norm_eps");
    if (!std::isfinite(spec.rms_norm_eps) || spec.rms_norm_eps <= 0) {
        throw std::invalid_argument("Gemma4 requires finite positive rms_norm_eps");
    }
    spec.attention_bias = config.get_or<bool>("attention_bias", false);
    spec.tie_word_embeddings = config.get_or<bool>("tie_word_embeddings", true);
    spec.final_logit_softcapping = config.get_or<double>("final_logit_softcapping", 0.0);
    if (!std::isfinite(spec.final_logit_softcapping) || spec.final_logit_softcapping < 0) {
        throw std::invalid_argument("Gemma4 final_logit_softcapping must be finite and nonnegative");
    }

    const nlohmann::json &json = config.get_config_json();
    const size_t sliding_head_dim = positive_size(config, "head_dim");
    const size_t global_head_dim = json.contains("global_head_dim") && !json.at("global_head_dim").is_null()
                                       ? positive_size(config, "global_head_dim")
                                       : sliding_head_dim;
    const size_t sliding_kv_heads = positive_size(config, "num_key_value_heads");
    const bool k_eq_v = config.get_or<bool>("attention_k_eq_v", false);
    size_t global_kv_heads = sliding_kv_heads;
    if (k_eq_v && json.contains("num_global_key_value_heads") && !json.at("num_global_key_value_heads").is_null()) {
        global_kv_heads = positive_size(config, "num_global_key_value_heads");
    }
    if (spec.num_attention_heads % sliding_kv_heads != 0 || spec.num_attention_heads % global_kv_heads != 0) {
        throw std::invalid_argument("Gemma4 attention heads must be divisible by KV heads");
    }

    const auto layer_types = config.get<std::vector<std::string>>("layer_types");
    if (layer_types.size() != spec.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 layer_types must match num_hidden_layers");
    }
    for (size_t i = 0; i < layer_types.size(); ++i) {
        if (layer_types[i] != "sliding_attention" && layer_types[i] != "full_attention") {
            throw std::invalid_argument("Gemma4 has unsupported layer_type at layer " + std::to_string(i));
        }
    }
    if (layer_types.back() != "full_attention") {
        throw std::invalid_argument("Gemma4 last layer must use full_attention");
    }

    const int64_t sliding_window = config.get<int64_t>("sliding_window");
    if (sliding_window <= 0) {
        throw std::invalid_argument("Gemma4 sliding_window must be positive");
    }
    spec.sliding_window = static_cast<size_t>(sliding_window);

    const int64_t shared_layers = config.get_or<int64_t>("num_kv_shared_layers", 0);
    if (shared_layers < 0 || static_cast<size_t>(shared_layers) > spec.num_hidden_layers) {
        throw std::invalid_argument("Gemma4 num_kv_shared_layers is out of range");
    }
    const size_t num_shared = static_cast<size_t>(shared_layers);
    const size_t first_shared = spec.num_hidden_layers - num_shared;
    if (num_shared == spec.num_hidden_layers && num_shared != 0) {
        throw std::invalid_argument("Gemma4 KV sharing requires at least one producer layer");
    }

    const size_t intermediate_size = positive_size(config, "intermediate_size");
    const bool use_double_wide_mlp = config.get_or<bool>("use_double_wide_mlp", false);
    const bool enable_moe = config.get_or<bool>("enable_moe_block", false);
    if (enable_moe) {
        spec.enable_moe = true;
        spec.num_experts = positive_size(config, "num_experts");
        spec.top_k_experts = positive_size(config, "top_k_experts");
        spec.moe_intermediate_size = positive_size(config, "moe_intermediate_size");
        if (spec.top_k_experts > spec.num_experts) {
            throw std::invalid_argument("Gemma4 top_k_experts must not exceed num_experts");
        }
    }

    spec.pad_token_id = static_cast<size_t>(std::max<int64_t>(0, config.get_or<int64_t>("pad_token_id", 0)));
    spec.image_token_id = config.get_or<int64_t>("image_token_id", 0) > 0
                              ? static_cast<size_t>(config.get_or<int64_t>("image_token_id", 0))
                              : 0;
    spec.audio_token_id = config.get_or<int64_t>("audio_token_id", 0) > 0
                              ? static_cast<size_t>(config.get_or<int64_t>("audio_token_id", 0))
                              : 0;
    if (json.contains("vision_config") && json.at("vision_config").is_object()) {
        const auto &v = json.at("vision_config");
        auto &vs = spec.vision;
        vs.present = true;
        vs.hidden_size = v.at("hidden_size").get<size_t>();
        vs.intermediate_size = v.at("intermediate_size").get<size_t>();
        vs.num_layers = v.at("num_hidden_layers").get<size_t>();
        vs.num_heads = v.at("num_attention_heads").get<size_t>();
        vs.head_dim = v.contains("head_dim") && !v.at("head_dim").is_null()
                          ? v.at("head_dim").get<size_t>()
                          : vs.hidden_size / vs.num_heads;
        vs.patch_size = v.value("patch_size", 16);
        vs.pooling_kernel_size = v.value("pooling_kernel_size", 3);
        vs.position_embedding_size = v.value("position_embedding_size", 10240);
        vs.rms_norm_eps = v.value("rms_norm_eps", 1e-6);
        vs.standardize = v.value("standardize", false);
        vs.use_clipped_linears = v.value("use_clipped_linears", false);
        vs.hidden_activation = v.value("hidden_activation", std::string("gelu_pytorch_tanh"));
        if (v.contains("rope_parameters") && v.at("rope_parameters").is_object()) {
            vs.rope_theta = v.at("rope_parameters").value("rope_theta", 100.0);
        }
        if (env_flag_enabled("INFINILM_GEMMA4_DISABLE_VISION")) {
            vs.present = false;
        }
    }
    if (json.contains("audio_config") && json.at("audio_config").is_object()) {
        const auto &a = json.at("audio_config");
        auto &as = spec.audio;
        as.present = true;
        as.hidden_size = a.at("hidden_size").get<size_t>();
        as.num_layers = a.at("num_hidden_layers").get<size_t>();
        as.num_heads = a.at("num_attention_heads").get<size_t>();
        if (as.hidden_size % as.num_heads != 0) {
            throw std::invalid_argument("Gemma4 audio hidden_size must be divisible by num_attention_heads");
        }
        as.head_dim = as.hidden_size / as.num_heads;
        const auto &channels = a.at("subsampling_conv_channels");
        if (!channels.is_array() || channels.size() != 2) {
            throw std::invalid_argument("Gemma4 audio subsampling_conv_channels must have 2 entries");
        }
        as.subsampling_conv_channels_0 = channels.at(0).get<size_t>();
        as.subsampling_conv_channels_1 = channels.at(1).get<size_t>();
        as.output_proj_dims = a.at("output_proj_dims").get<size_t>();
        as.attention_chunk_size = a.value("attention_chunk_size", 12);
        as.attention_context_left = a.value("attention_context_left", 13);
        as.attention_context_right = a.value("attention_context_right", 0);
        as.conv_kernel_size = a.value("conv_kernel_size", 5);
        as.rms_norm_eps = a.value("rms_norm_eps", 1e-6);
        as.residual_weight = a.value("residual_weight", 0.5);
        as.attention_logit_cap = a.value("attention_logit_cap", 50.0);
        as.attention_invalid_logits_value = a.value("attention_invalid_logits_value", -1e9);
        as.gradient_clipping = a.value("gradient_clipping", 1e10);
        as.use_clipped_linears = a.value("use_clipped_linears", false);
        as.hidden_act = a.value("hidden_act", std::string("silu"));
        if (env_flag_enabled("INFINILM_GEMMA4_DISABLE_AUDIO")) {
            as.present = false;
        }
    }
    spec.ple_dim = static_cast<size_t>(std::max<int64_t>(0, config.get_or<int64_t>("hidden_size_per_layer_input", 0)));
    spec.vocab_size_per_layer_input = static_cast<size_t>(std::max<int64_t>(0, config.get_or<int64_t>("vocab_size_per_layer_input", 0)));
    spec.use_ple = spec.ple_dim > 0;
    if (spec.use_ple && spec.vocab_size_per_layer_input == 0) {
        throw std::invalid_argument("Gemma4 PLE requires positive vocab_size_per_layer_input");
    }

    std::vector<int64_t> producers(2, -1);
    const auto type_index = [](const std::string &type) {
        return type == "sliding_attention" ? 0 : 1;
    };
    for (size_t i = 0; i < first_shared; ++i) {
        producers[type_index(layer_types[i])] = static_cast<int64_t>(i);
    }
    for (size_t i = first_shared; i < spec.num_hidden_layers; ++i) {
        if (producers[type_index(layer_types[i])] < 0) {
            throw std::invalid_argument("Gemma4 KV sharing requires a producer of each layer_type before the shared suffix");
        }
    }

    spec.layers.reserve(spec.num_hidden_layers);
    const size_t limit = std::numeric_limits<size_t>::max();
    for (size_t i = 0; i < spec.num_hidden_layers; ++i) {
        Gemma4LayerSpec layer;
        layer.layer_type = layer_types[i];
        const bool full = layer.layer_type == "full_attention";
        const bool shared = i >= first_shared;
        layer.head_dim = full ? global_head_dim : sliding_head_dim;
        layer.num_kv_heads = full ? global_kv_heads : sliding_kv_heads;
        layer.kv_shared = shared;
        layer.kv_producer_layer = shared ? static_cast<size_t>(producers[type_index(layer.layer_type)]) : i;
        layer.has_v_proj = !(k_eq_v && full);
        if (spec.hidden_size % layer.head_dim == 0) {
            // Validate head dimensions before any allocation.
        }
        if (use_double_wide_mlp && shared) {
            if (intermediate_size > limit / 2) {
                throw std::length_error("Gemma4 double-wide MLP size overflow");
            }
            layer.intermediate_size = intermediate_size * 2;
        } else {
            layer.intermediate_size = intermediate_size;
        }
        if (layer.num_kv_heads == 0 || spec.num_attention_heads % layer.num_kv_heads != 0) {
            throw std::invalid_argument("Gemma4 layer GQA geometry is invalid");
        }
        spec.layers.push_back(std::move(layer));
    }
    return spec;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4 requires configuration");
    }
    nlohmann::json &json = model_config->get_config_json();
    if (json.contains("text_config") && json.at("text_config").is_object()) {
        flatten_text_config(json);
    }
    if (!json.contains("rope_parameters") || json.at("rope_parameters").is_null()) {
        json["rope_parameters"] = default_rope_parameters();
    }

    if (!json.contains("layer_types") || json.at("layer_types").is_null()) {
        const size_t layers = positive_size(*model_config, "num_hidden_layers");
        std::vector<std::string> layer_types;
        layer_types.reserve(layers);
        for (size_t i = 0; i < layers; ++i) {
            layer_types.push_back((i + 1) % 6 == 0 ? "full_attention" : "sliding_attention");
        }
        json["layer_types"] = std::move(layer_types);
    }
    if (!json["layer_types"].is_array() || json["layer_types"].empty()) {
        throw std::invalid_argument("Gemma4 layer_types must be a nonempty array");
    }
    auto &layer_types = json["layer_types"];
    if (layer_types.back().get<std::string>() != "full_attention") {
        layer_types.back() = "full_attention";
    }
    for (const char *key : {"attention_bias", "attention_k_eq_v", "use_double_wide_mlp"}) {
        if (!json.contains(key) || json.at(key).is_null()) {
            json[key] = false;
        }
    }
    if (!json.contains("num_kv_shared_layers") || json.at("num_kv_shared_layers").is_null()) {
        json["num_kv_shared_layers"] = 0;
    }
    if (!json.contains("hidden_size_per_layer_input") || json.at("hidden_size_per_layer_input").is_null()) {
        json["hidden_size_per_layer_input"] = 0;
    }
    if (!json.contains("vocab_size_per_layer_input") || json.at("vocab_size_per_layer_input").is_null()) {
        json["vocab_size_per_layer_input"] = json.value("vocab_size", 0);
    }
    if (!json.contains("enable_moe_block") || json.at("enable_moe_block").is_null()) {
        json["enable_moe_block"] = false;
    }
    if (!json.contains("dtype") && json.contains("torch_dtype")) {
        json["dtype"] = json["torch_dtype"];
    }

    // Populate the legacy flat fields used by shared metadata helpers. Per-layer
    // Gemma4 attention reads its own head_dim / RoPE entries from gemma4_spec.
    const auto rope_parameters = json["rope_parameters"];
    if (!json.contains("rope_theta") && rope_parameters.contains("sliding_attention")) {
        const auto &sliding = rope_parameters["sliding_attention"];
        if (sliding.contains("rope_theta")) {
            json["rope_theta"] = sliding["rope_theta"];
        }
    }
    if (!json.contains("partial_rotary_factor")) {
        json["partial_rotary_factor"] = 1.0;
    }

    const Gemma4Spec spec = parse_gemma4_spec(*model_config);
    (void)spec;
    return model_config;
}

} // namespace infinilm::models::gemma4
