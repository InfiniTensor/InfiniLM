#include "model_config.hpp"
#include "../layers/rotary_embedding/rope.hpp"
#include <filesystem>

namespace infinilm::config {
ModelConfig::ModelConfig(const nlohmann::json &json) : config_json(json) {
    initialize_checkpoint_quantization();
}

ModelConfig::ModelConfig(const std::string &path) {
    std::ifstream file(path);
    if (file.is_open()) {
        file >> config_json;
        if (config_json.value("model_type", "") == "deepseek_v4") {
            const auto description = std::filesystem::path(path).parent_path() / "quant_model_description.json";
            if (std::ifstream metadata{description}; metadata) {
                const auto quant = nlohmann::json::parse(metadata);
                if (quant.value("model_quant_type", "") == "W8A8_DYNAMIC") {
                    config_json["model_quant_type"] = "W8A8_DYNAMIC";
                }
            }
        }
        initialize_checkpoint_quantization();
    } else {
        throw std::runtime_error("Could not open config file: " + path);
    }
}

void ModelConfig::initialize_checkpoint_quantization() {
    if (!config_json.is_object()) {
        return;
    }
    const auto type = config_json.value("model_type", "");
    if (type != "deepseek_v4" && type != "deepseek_v4_mtp") {
        return;
    }
    dspark_ = config_json.value("dspark_block_size", 0) == 5;
    if (dspark_) {
        return;
    }
    if ((!config_json.contains("quantization_config") || config_json["quantization_config"].is_null())
        && config_json.contains("compression_config")) {
        config_json["quantization_config"] = config_json.at("compression_config");
    }
    const auto quant = config_json.value("quantization_config", nlohmann::json{});
    const bool fp8 = quant.is_object() && quant.value("quant_method", "") == "fp8";
    dynamic_w8a8_ = config_json.value("model_quant_type", "") == "W8A8_DYNAMIC";
    if (dynamic_w8a8_) {
        if (fp8 || config_json.value("expert_dtype", "") == "fp8") {
            throw std::invalid_argument("Conflicting DeepSeek V4 FP8 and W8A8 metadata");
        }
        // The dynamic checkpoint describes its symmetric, per-channel weights
        // in a sidecar rather than a compressed-tensors configuration.
        const nlohmann::json weights = {{"num_bits", 8}, {"type", "int"}, {"strategy", "channel"}, {"symmetric", true}, {"dynamic", false}};
        const nlohmann::json activations = {{"num_bits", 8}, {"type", "int"}, {"strategy", "token"}, {"symmetric", true}, {"dynamic", true}};
        config_json["quantization_config"] = {
            {"quant_method", "compressed-tensors"},
            {"format", "int-quantized"},
            {"config_groups", {{"group_0", {{"weights", weights}, {"input_activations", activations}}}}}};
    }
    if (fp8 || dynamic_w8a8_) {
        checkpoint_quant_.emplace(config_json.at("quantization_config"));
    } else {
        weight_layout_ = QuantConfig::weight_layout(config_json);
    }
}

std::shared_ptr<infinilm::layers::RoPE> ModelConfig::get_or_create_rope(
    const std::string &key,
    const std::function<std::shared_ptr<infinilm::layers::RoPE>()> &create) const {
    std::lock_guard<std::mutex> lock(rope_cache_->mutex);
    auto it = rope_cache_->entries.find(key);
    if (it != rope_cache_->entries.end()) {
        return it->second;
    }
    auto rope = create();
    rope_cache_->entries.emplace(key, rope);
    return rope;
}

infinilm::quantization::QuantScheme
ModelConfig::get_quant_scheme() const {
    return get_quant_config().get_quant_scheme();
}

infinilm::runtime::DataType ModelConfig::get_dtype() const {
    std::string dtype_str;
    if (config_json.contains("dtype")) {
        dtype_str = this->get<std::string>("dtype");
    } else if (config_json.contains("torch_dtype")) {
        dtype_str = this->get<std::string>("torch_dtype");
    } else {
        throw std::runtime_error("ModelConfig::get_dtype(): No dtype or torch_dtype found in config");
    }

    return parse_dtype(dtype_str);
}

size_t ModelConfig::get_rotary_dim() const {
    size_t head_dim = get_head_dim();
    double partial_rotary_factor = get_or<double>("partial_rotary_factor", 1.0);

    if (partial_rotary_factor <= 0.0 || partial_rotary_factor >= 1.0) {
        return head_dim;
    }

    size_t rotary_dim = static_cast<size_t>(std::llround(
        static_cast<double>(head_dim) * partial_rotary_factor));
    rotary_dim = std::clamp(rotary_dim, static_cast<size_t>(2), head_dim);

    if (rotary_dim % 2 != 0) {
        rotary_dim -= 1;
    }
    return std::max(rotary_dim, static_cast<size_t>(2));
}

std::ostream &operator<<(std::ostream &os, const ModelConfig &config) {
    os << config.config_json.dump(4);
    return os;
}

} // namespace infinilm::config
