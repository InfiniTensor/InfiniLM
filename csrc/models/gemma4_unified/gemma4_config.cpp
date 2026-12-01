#include "gemma4_config.hpp"

#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {

std::shared_ptr<config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4Unified text configuration is required");
    }
    const std::string model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4_unified_text" && model_type != "gemma4_unified") {
        throw std::runtime_error(
            "create_gemma4_unified_text_model_config: model_type is not gemma4_unified(_text)");
    }
    auto &json = model_config->get_config_json();
    // framework validator reads these flat keys; real checkpoint config nests
    // them under text_config, so the top-level adapter copies them up.
    if (json.contains("text_config")) {
        const auto &text = json["text_config"];
        for (const char *key : {"hidden_size", "vocab_size", "num_hidden_layers",
                                "num_attention_heads", "num_key_value_heads",
                                "intermediate_size", "rms_norm_eps", "max_position_embeddings",
                                "final_logit_softcapping", "sliding_window", "head_dim",
                                "global_head_dim", "num_global_key_value_heads"}) {
            if (!json.contains(key) && text.contains(key)) {
                json[key] = text[key];
            }
        }
    }
    if (!json.contains("head_dim")) {
        json["head_dim"] = json.value("head_dim", 256);
    }
    return model_config;
}

std::shared_ptr<config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<config::ModelConfig> model_config) {
    if (!model_config) {
        throw std::invalid_argument("Gemma4Unified configuration is required");
    }
    const std::string model_type = model_config->get<std::string>("model_type");
    if (model_type != "gemma4_unified") {
        throw std::runtime_error(
            "create_gemma4_unified_model_config: model_type is not gemma4_unified");
    }
    auto &json = model_config->get_config_json();
    if (json.contains("text_config")) {
        auto text = std::make_shared<config::ModelConfig>(json["text_config"]);
        create_gemma4_unified_text_model_config(text);
        json["text_config"] = text->get_config_json();
    }
    if (!json.contains("torch_dtype") && json.contains("dtype")) {
        json["torch_dtype"] = json["dtype"];
    }
    return model_config;
}

} // namespace infinilm::models::gemma4_unified
