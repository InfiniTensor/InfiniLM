#pragma once
#include "../layers/quantization/quantization.hpp"
#include "../utils.hpp"
#include "nlohmann/json.hpp"
#include <optional>
#include <stdexcept>

namespace infinilm::config {

class QuantConfig {
    // QuantConfig is used to store and parse the "quantization" field from config.json.
    // This is currently a basic version and will be extended in the future.
public:
    // Storage metadata can differ from the activation quantization scheme.
    struct WeightLayout {
        int expert_bits = 0;
        bool quantized_wo_a = false;
    };

    static WeightLayout weight_layout(const nlohmann::json &config);

    QuantConfig() = default;
    QuantConfig(const nlohmann::json &json);

    std::shared_ptr<infinilm::quantization::BaseQuantization> get_quantization_method() const;

    infinilm::quantization::QuantScheme get_quant_scheme() const {
        if (quantization_method != nullptr) {
            return quantization_method->get_quant_scheme();
        } else {
            return infinilm::quantization::QuantScheme::NONE;
        }
    }

    void set_kv_quant_scheme(infinilm::runtime::DataType kv_cache_dtype) {
        if (kv_cache_dtype != infinilm::runtime::DataType::kInt8) {
            throw std::invalid_argument("KV quantization requires int8 storage");
        }
        kv_quant_scheme = infinilm::quantization::KVQuantAlgo::INT8;
        kv_cache_dtype_ = kv_cache_dtype;
    }

    infinilm::quantization::KVQuantAlgo get_kv_quant_scheme() const {
        return kv_quant_scheme;
    }

    std::optional<infinilm::runtime::DataType> get_kv_cache_dtype() const {
        if (this->kv_cache_dtype_.has_value()) {
            return this->kv_cache_dtype_;
        }
        return std::nullopt;
    }

private:
    std::shared_ptr<infinilm::quantization::BaseQuantization> create_quantization_method() const;

    nlohmann::json quantization_config;
    std::shared_ptr<infinilm::quantization::BaseQuantization> quantization_method;

    infinilm::quantization::KVQuantAlgo kv_quant_scheme = infinilm::quantization::KVQuantAlgo::NONE;
    std::optional<infinilm::runtime::DataType> kv_cache_dtype_ = std::nullopt;
};

} // namespace infinilm::config
