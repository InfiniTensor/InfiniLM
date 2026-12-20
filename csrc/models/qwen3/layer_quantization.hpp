#pragma once

#include <algorithm>
#include "../../config/model_config.hpp"

namespace infinilm::models::qwen3 {

// The converter emits an exact whole-layer exclusion for each sensitive
// decoder block. Keep attention and experts on the same checkpoint layout.
inline bool keeps_bf16_layer(const config::ModelConfig &config, size_t layer) {
    if (config.get_quant_scheme() != quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8
        || config.get<std::string>("model_type") != "qwen3_moe") {
        return false;
    }
    const auto &quant = config.get_config_json().at("quantization_config");
    if (!quant.contains("ignore")) {
        return false;
    }
    const auto &ignore = quant.at("ignore");
    const auto pattern = R"(re:model\.layers\.)" + std::to_string(layer) + R"(\..*)";
    return std::find(ignore.begin(), ignore.end(), pattern) != ignore.end();
}

} // namespace infinilm::models::qwen3
