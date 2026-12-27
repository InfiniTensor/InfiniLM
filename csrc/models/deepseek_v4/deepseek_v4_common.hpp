#pragma once

#include "../../layers/linear/linear.hpp"
#include "../../layers/quantization/compressed_tensors.hpp"

#include <memory>
#include <stdexcept>

namespace infinilm::models::deepseek_v4 {

inline std::shared_ptr<infinilm::quantization::BaseQuantization> int8_quantization() {
    return std::make_shared<infinilm::quantization::CompressedTensors>(nlohmann::json::object());
}

inline bool uses_wo_a_w8a16(const nlohmann::json &config) {
    const nlohmann::json::json_pointer path("/quantization_config/config_groups/wo_a_w8a16");
    if (!config.contains(path)) {
        return false;
    }
    const auto &group = config.at(path);
    const auto &weights = group.at("weights");
    if (group.at("targets") != nlohmann::json::array({R"(re:.*\.attn\.wo_a$)"})
        || !group.at("input_activations").is_null() || weights.at("num_bits") != 8
        || weights.at("type") != "int" || weights.at("strategy") != "channel"
        || weights.at("symmetric") != true) {
        throw std::invalid_argument("deepseek_v4: expected symmetric channel-wise W8A16 for wo_a");
    }
    return true;
}

// `mtp.0` keeps a BF16 main projection. `mtp.2` is the DSpark Markov and confidence head.
enum class MtpKind {
    None,
    MainProj,
    Markov,
};

// The two index slots are only populated for long-context ratio-4 layers.
inline constexpr size_t kKvCachesPerLayer = 5;
inline constexpr size_t kSwaCacheSlot = 0;
inline constexpr size_t kCompressedCacheSlot = 1;
inline constexpr size_t kStateCacheSlot = 2;
inline constexpr size_t kIndexCacheSlot = 3;
inline constexpr size_t kIndexStateSlot = 4;

} // namespace infinilm::models::deepseek_v4
