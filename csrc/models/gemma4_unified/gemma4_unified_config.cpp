#include "gemma4_unified_config.hpp"
#include "../models_registry.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

nlohmann::json &object(nlohmann::json &json, const char *key) {
    if (!json.contains(key) || !json.at(key).is_object()) {
        throw std::invalid_argument(std::string("Gemma4Unified requires object '") + key + "'");
    }
    return json.at(key);
}

size_t positive(const nlohmann::json &json, const char *key) {
    if (!json.contains(key) || !json.at(key).is_number_integer()) {
        throw std::invalid_argument(std::string("Gemma4Unified requires integer '") + key + "'");
    }
    const auto value = json.at(key).get<int64_t>();
    if (value <= 0) {
        throw std::invalid_argument(std::string("Gemma4Unified requires positive '") + key + "'");
    }
    return static_cast<size_t>(value);
}

double finite_positive(const nlohmann::json &json, const char *key, double fallback) {
    if (!json.contains(key)) {
        return fallback;
    }
    const double value = json.at(key).get<double>();
    if (!std::isfinite(value) || value <= 0.0) {
        throw std::invalid_argument(std::string("Gemma4Unified requires finite positive '") + key + "'");
    }
    return value;
}

} // namespace

std::vector<LayerGeometry> layer_geometries(
    const std::shared_ptr<infinilm::config::ModelConfig> &model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4Unified layer_geometries requires configuration");
    }
    const auto &json = model_config->get_config_json();
    if (!json.contains("infinilm_layer_config") || !json.at("infinilm_layer_config").is_array()) {
        throw std::invalid_argument("Gemma4Unified requires materialised infinilm_layer_config");
    }
    const auto &layers = json.at("infinilm_layer_config");
    std::vector<LayerGeometry> result;
    result.reserve(layers.size());
    for (const auto &entry : layers) {
        LayerGeometry geometry;
        geometry.head_dim = positive(entry, "head_dim");
        geometry.num_key_value_heads = positive(entry, "num_key_value_heads");
        geometry.rotary_dim = positive(entry, "rotary_dim");
        geometry.rope_theta = finite_positive(entry, "rope_theta", 10000.0);
        geometry.window_left = entry.at("window_left").get<int64_t>();
        geometry.sliding = entry.at("sliding").get<bool>();
        geometry.k_eq_v = entry.value("k_eq_v", false);
        result.push_back(geometry);
    }
    return result;
}

std::shared_ptr<infinilm::config::ModelConfig> prepare_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4Unified requires configuration");
    }
    nlohmann::json &json = model_config->get_config_json();
    nlohmann::json &text = object(json, "text_config");

    // Flatten the nested text configuration.  InfiniLM's generic layers consume
    // top-level fields; the outer model_type stays `gemma4_unified`.
    for (auto it = text.begin(); it != text.end(); ++it) {
        if (!json.contains(it.key())) {
            json[it.key()] = it.value();
        }
    }
    if (!json.contains("dtype") && json.contains("torch_dtype")) {
        json["dtype"] = json["torch_dtype"];
    }

    const size_t hidden = positive(text, "hidden_size");
    const size_t heads = positive(text, "num_attention_heads");
    const size_t kv_heads = positive(text, "num_key_value_heads");
    const size_t layers = positive(text, "num_hidden_layers");
    const size_t context = positive(text, "max_position_embeddings");
    if (heads % kv_heads != 0) {
        throw std::invalid_argument("Gemma4Unified GQA heads must be divisible by KV heads");
    }

    const double eps = finite_positive(text, "rms_norm_eps", 1e-6);
    json["rms_norm_eps"] = eps;
    json["attention_bias"] = text.value("attention_bias", false);
    json["attention_output_bias"] = false;
    json["hidden_activation"] = text.value("hidden_activation", "gelu_pytorch_tanh");

    // HuggingFace's default pattern is one full-attention layer every sixth
    // layer; the last layer is always full attention.
    std::vector<std::string> layer_types;
    if (text.contains("layer_types") && text.at("layer_types").is_array()) {
        for (const auto &value : text.at("layer_types")) {
            layer_types.push_back(value.get<std::string>());
        }
    } else {
        const size_t interval = static_cast<size_t>(text.value("full_attention_interval", 6));
        if (interval == 0) {
            throw std::invalid_argument("Gemma4Unified full_attention_interval must be positive");
        }
        for (size_t i = 0; i < layers; ++i) {
            layer_types.push_back((i + 1) % interval == 0 ? "full_attention" : "sliding_attention");
        }
        layer_types.back() = "full_attention";
    }
    if (layer_types.size() != layers) {
        throw std::invalid_argument("Gemma4Unified layer_types must match num_hidden_layers");
    }
    for (auto &type : layer_types) {
        if (type != "sliding_attention" && type != "full_attention") {
            throw std::invalid_argument("Gemma4Unified has unsupported layer_type: " + type);
        }
    }
    layer_types.back() = "full_attention";
    json["layer_types"] = layer_types;

    // Per-layer geometry.  HuggingFace overrides full-attention layers with
    // `global_head_dim` (512 by default) via `per_layer_config`.
    const size_t sliding_head_dim = text.contains("head_dim")
                                      ? positive(text, "head_dim")
                                      : hidden / heads;
    const size_t full_head_dim = static_cast<size_t>(text.value("global_head_dim", 512));
    const size_t window = static_cast<size_t>(text.value("sliding_window", 1024));
    if (window == 0) {
        throw std::invalid_argument("Gemma4Unified sliding_window must be positive");
    }
    json["head_dim"] = sliding_head_dim;
    json["sliding_window"] = window;
    json["infinilm_window_size"] = nlohmann::json::array({static_cast<int64_t>(window) - 1, 0});

    // RoPE parameters are keyed by layer type in the HuggingFace config.
    // `proportional` means partial rotary: rotary_dim = head_dim * factor.
    const auto rope_parameters = text.value("rope_parameters", nlohmann::json::object());
    const auto rope_for = [&rope_parameters](const std::string &type) {
        nlohmann::json params = nlohmann::json::object();
        if (rope_parameters.is_object() && rope_parameters.contains(type) && rope_parameters.at(type).is_object()) {
            params = rope_parameters.at(type);
        }
        return params;
    };
    const auto sliding_rope = rope_for("sliding_attention");
    const auto full_rope = rope_for("full_attention");

    const auto rotary_dim_for = [](size_t head_dim, const nlohmann::json &params) {
        const double factor = params.value("partial_rotary_factor", 1.0);
        if (!std::isfinite(factor) || factor <= 0.0 || factor > 1.0) {
            throw std::invalid_argument("Gemma4Unified invalid partial_rotary_factor");
        }
        const double raw = static_cast<double>(head_dim) * factor;
        const size_t rotary = static_cast<size_t>(std::lround(raw));
        if (rotary == 0 || rotary > head_dim || rotary % 2 != 0) {
            throw std::invalid_argument("Gemma4Unified rotary_dim must be even and within head_dim");
        }
        return rotary;
    };

    // Full-attention layers with `attention_k_eq_v` shrink the KV projection
    // to `num_global_key_value_heads` and reuse raw K as V (no v_proj/v_norm
    // weight).  HF materialises this into `per_layer_config`; older checkpoints
    // such as google/gemma-4-12B-it only ship the two scalar fields, so derive
    // the same override here and let an explicit `per_layer_config` win.
    const bool k_eq_v = text.value("attention_k_eq_v", false);
    size_t global_kv_heads = 0;
    if (text.contains("num_global_key_value_heads")
        && text.at("num_global_key_value_heads").is_number_integer()) {
        const auto value = text.at("num_global_key_value_heads").get<int64_t>();
        if (value > 0) {
            global_kv_heads = static_cast<size_t>(value);
        }
    }

    double softcap = 0.0;
    if (text.contains("final_logit_softcapping")
        && text.at("final_logit_softcapping").is_number()) {
        softcap = text.at("final_logit_softcapping").get<double>();
        if (!std::isfinite(softcap) || softcap <= 0.0) {
            throw std::invalid_argument("Gemma4Unified invalid final_logit_softcapping");
        }
    }
    json["final_logit_softcapping"] = softcap;

    nlohmann::json layer_geometry_json = nlohmann::json::array();
    const auto per_layer_config = text.value("per_layer_config", nlohmann::json::object());
    for (size_t i = 0; i < layers; ++i) {
        const bool sliding = layer_types[i] == "sliding_attention";
        size_t head_dim = sliding ? sliding_head_dim : full_head_dim;
        size_t layer_kv_heads = kv_heads;
        if (!sliding && k_eq_v && global_kv_heads > 0) {
            layer_kv_heads = global_kv_heads;
        }
        if (per_layer_config.is_object() && per_layer_config.contains(std::to_string(i))) {
            const auto &override = per_layer_config.at(std::to_string(i));
            if (override.contains("head_dim")) {
                head_dim = positive(override, "head_dim");
            }
            if (override.contains("num_key_value_heads")) {
                layer_kv_heads = positive(override, "num_key_value_heads");
            }
        }
        if (head_dim < 2 || heads % layer_kv_heads != 0) {
            throw std::invalid_argument("Gemma4Unified per-layer attention geometry is invalid");
        }
        const auto &params = sliding ? sliding_rope : full_rope;
        const double theta = finite_positive(params, "rope_theta", sliding ? 10000.0 : 1000000.0);
        const size_t rotary_dim = rotary_dim_for(head_dim, params);

        nlohmann::json entry = nlohmann::json::object();
        entry["head_dim"] = head_dim;
        entry["num_key_value_heads"] = layer_kv_heads;
        entry["rotary_dim"] = rotary_dim;
        entry["rope_theta"] = theta;
        entry["window_left"] = sliding ? static_cast<int64_t>(window) - 1 : -1;
        entry["sliding"] = sliding;
        entry["k_eq_v"] = !sliding && k_eq_v;
        layer_geometry_json.push_back(std::move(entry));
    }
    json["infinilm_layer_config"] = std::move(layer_geometry_json);

    // Top-level RoPE metadata describes the sliding path and is consumed by
    // generic helpers; per-layer overrides are read from the array above.
    json["rope_theta"] = finite_positive(sliding_rope, "rope_theta", 10000.0);
    json["partial_rotary_factor"] = sliding_rope.value("partial_rotary_factor", 1.0);
    json["max_position_embeddings"] = context;
    json["infinilm_embedding_scale"] = std::sqrt(static_cast<double>(hidden));

    models::validate_dense_construction_metadata(model_config, "Gemma4Unified");
    return model_config;
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config || model_config->get<std::string>("model_type") != "gemma4_unified") {
        throw std::invalid_argument("create_gemma4_unified_model_config: model_type is not gemma4_unified");
    }
    return prepare_gemma4_unified_model_config(std::move(model_config));
}

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config || model_config->get<std::string>("model_type") != "gemma4_unified_text") {
        throw std::invalid_argument("create_gemma4_unified_text_model_config: model_type is not gemma4_unified_text");
    }
    nlohmann::json &json = model_config->get_config_json();
    const size_t hidden = positive(json, "hidden_size");
    const size_t heads = positive(json, "num_attention_heads");
    if (!json.contains("head_dim") || !json.at("head_dim").is_number_integer()) {
        json["head_dim"] = hidden / heads;
    }
    json["attention_bias"] = json.value("attention_bias", false);
    models::validate_dense_construction_metadata(model_config, "Gemma4Unified text");
    return model_config;
}

} // namespace infinilm::models::gemma4_unified
