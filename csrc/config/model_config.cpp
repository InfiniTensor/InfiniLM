#include "model_config.hpp"
#include "../layers/rotary_embedding/rope.hpp"

namespace infinilm::config {
namespace {

// The W8A8-NN checkpoint is accompanied by a complete sidecar config whose
// quantization_config is intentionally null.  Keep the sidecar's tensor-layout
// metadata, but materialize the regular compressed-tensors description used by
// the native loader.  This is deliberately gated by the explicit override so
// ordinary BF16 and quantized checkpoints retain their original semantics.
void materialize_qwen3_w8a8_nn_quantization(nlohmann::json &config) {
    if (config.value("model_type", "") != "qwen3_moe"
        || config.value("infinilm_quantization_override", "") != "w8a8_nn") {
        return;
    }
    const auto it = config.find("quantization_config");
    if (it != config.end() && !it->is_null()) {
        return;
    }

    const auto channel_weights = nlohmann::json{
        {"num_bits", 8}, {"type", "int"}, {"symmetric", true}, {"strategy", "channel"}, {"group_size", nullptr}, {"dynamic", false}};
    const auto token_activations = nlohmann::json{
        {"num_bits", 8}, {"type", "int"}, {"symmetric", true}, {"strategy", "token"}, {"group_size", nullptr}, {"dynamic", true}};
    config["quantization_config"] = {
        {"quant_method", "compressed-tensors"},
        {"format", "iluvatar-mixed"},
        {"config_groups",
         {{"routed_experts",
           {{"targets", nlohmann::json::array({R"(re:.*\.experts)"})},
            {"weights", channel_weights},
            {"input_activations", token_activations},
            {"output_activations", nullptr},
            {"iluvatar", {{"gemm_format", "NN"}}}}},
          {"dense_linears",
           {{"format", "int-quantized"},
            {"targets", nlohmann::json::array({R"(re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$)"})},
            {"weights", channel_weights},
            {"input_activations", token_activations},
            {"output_activations", nullptr},
            {"iluvatar",
             {{"gemm_format", "TN"}, {"mixed_strategy", "CHANNEL"}, {"gemm_mode", "PERF"}}}}}}},
        {"ignore", nlohmann::json::array({"lm_head", R"(re:.*\.embed_tokens$)",
                                          R"(re:.*norm.*)", R"(re:.*\.mlp\.gate$)"})}};
}

} // namespace

ModelConfig::ModelConfig(const nlohmann::json &json) : config_json(json) {
    materialize_qwen3_w8a8_nn_quantization(config_json);
}

ModelConfig::ModelConfig(const std::string &path) {
    std::ifstream file(path);
    if (file.is_open()) {
        file >> config_json;
        file.close();
    } else {
        throw std::runtime_error("Could not open config file: " + path);
    }
    materialize_qwen3_w8a8_nn_quantization(config_json);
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
