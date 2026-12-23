#pragma once

#include "../layers/rotary_embedding/rope.hpp"
#include "../utils.hpp"
#include "quant_config.hpp"
#include <fstream>
#include <functional>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace infinilm::config {
class ModelConfig {
    // Model config is implemented using nlohmann/json and is primarily used for advanced configuration
    // beyond the standard model config. It is initialized via ModelConfig(const std::string& path)
    // and passed through the InferEngine during inference.
public:
    ModelConfig() = default;
    ModelConfig(const nlohmann::json &json);
    ModelConfig(const std::string &path);

    nlohmann::json &get_config_json() {
        return config_json;
    }
    const nlohmann::json &get_config_json() const {
        return config_json;
    }

    // Template Function to get a value by key with type safety
    template <typename T>
    T get(const std::string &key) const {
        if (!config_json.contains(key)) {
            throw std::out_of_range("Key '" + key + "' not found in config.");
        }
        try {
            return config_json.at(key).get<T>();
        } catch (const nlohmann::json::type_error &e) {
            throw std::runtime_error("Type conversion failed for key '" + key + "': " + std::string(e.what()));
        }
    }

    template <typename T>
    T get_or(const std::string &key, const T &default_value) const {
        return get_or<T>({std::string_view(key)}, default_value);
    }

    template <typename T>
    T get_or(std::initializer_list<std::string_view> keys, const T &default_value) const {
        for (std::string_view key : keys) {
            if (key.empty()) {
                continue;
            }
            auto it = config_json.find(std::string(key));
            if (it == config_json.end() || it->is_null()) {
                continue;
            }
            try {
                return it->get<T>();
            } catch (const nlohmann::json::type_error &) {
                return default_value;
            }
        }
        return default_value;
    }

    template <typename T>
    T get_or_alias(const std::string &key, const std::string &alias, const T &default_value) const {
        return get_or<T>({key, alias}, default_value);
    }

    size_t get_kv_dim() const {
        return get<size_t>("hidden_size") * get<size_t>("num_key_value_heads") / get<size_t>("num_attention_heads");
    }
    size_t get_head_dim() const {
        if (config_json.contains("head_dim")) {
            return get<size_t>("head_dim");
        }
        return get<size_t>("hidden_size") / get<size_t>("num_attention_heads");
    }

    // Compute the actual rotary dimension based on partial rotation factor
    size_t get_rotary_dim() const;

    bool has_dspark_draft() const { return dspark_; }
    bool packed_experts() const { return weight_layout_.expert_bits == 4; }
    bool quantized_wo_a() const { return weight_layout_.quantized_wo_a; }
    bool uses_int8_experts_and_projection() const { return weight_layout_.expert_bits == 8 && quantized_wo_a(); }
    bool uses_channel_experts() const { return weight_layout_.expert_bits != 0 && !uses_int8_experts_and_projection(); }

    bool is_dynamic_w8a8() const {
        return dynamic_w8a8_;
    }

    QuantConfig get_quant_config() const {
        QuantConfig config = checkpoint_quant_ ? *checkpoint_quant_
                                               : QuantConfig(config_json.value("quantization_config", nlohmann::json{}));
        if (kv_cache_dtype_) {
            config.set_kv_quant_scheme(*kv_cache_dtype_);
        }
        return config;
    }

    std::shared_ptr<infinilm::quantization::BaseQuantization> get_quantization_method() const {
        if (checkpoint_quant_) {
            return checkpoint_quant_->get_quantization_method();
        }
        return get_quant_config().get_quantization_method();
    }

    infinilm::runtime::DataType get_dtype() const;
    infinilm::quantization::QuantScheme get_quant_scheme() const;

    void set_kv_quant_scheme(infinilm::runtime::DataType kv_cache_dtype) {
        if (kv_cache_dtype != infinilm::runtime::DataType::kInt8) {
            throw std::invalid_argument("KV quantization requires int8 storage");
        }
        kv_cache_dtype_ = kv_cache_dtype;
    }
    infinilm::quantization::KVQuantAlgo get_kv_quant_scheme() const {
        return kv_cache_dtype_ ? infinilm::quantization::KVQuantAlgo::INT8
                               : infinilm::quantization::KVQuantAlgo::NONE;
    }
    infinilm::runtime::DataType get_kv_cache_dtype() const {
        return kv_cache_dtype_ ? *kv_cache_dtype_ : get_dtype();
    }

    // Get reference to JSON value (non-const)
    nlohmann::json &get_ref(const std::string &key) {
        if (!config_json.contains(key)) {
            throw std::out_of_range("Key '" + key + "' not found in config.");
        }
        return config_json.at(key);
    }

    // Get const reference to JSON value
    const nlohmann::json &get_ref(const std::string &key) const {
        if (!config_json.contains(key)) {
            throw std::out_of_range("Key '" + key + "' not found in config.");
        }
        return config_json.at(key);
    }

    // Stream output operator
    friend std::ostream &operator<<(std::ostream &os, const ModelConfig &config);

    infinilm::layers::RoPE::Algo get_rope_algo() const {
        return rope_algo_;
    }

    void set_rope_algo(infinilm::layers::RoPE::Algo algo) {
        rope_algo_ = algo;
    }

    // RoPE tables belong to this model configuration's execution instance,
    // not to a process- or thread-global cache shared by unrelated models.
    std::shared_ptr<infinilm::layers::RoPE> get_or_create_rope(
        const std::string &key,
        const std::function<std::shared_ptr<infinilm::layers::RoPE>()> &create) const;

private:
    struct RopeCache {
        std::mutex mutex;
        std::unordered_map<std::string, std::shared_ptr<infinilm::layers::RoPE>> entries;
    };
    void initialize_checkpoint_quantization();
    nlohmann::json config_json;
    std::optional<QuantConfig> checkpoint_quant_;
    bool dynamic_w8a8_{false};
    bool dspark_{false};
    QuantConfig::WeightLayout weight_layout_;
    std::optional<infinilm::runtime::DataType> kv_cache_dtype_;

    infinilm::layers::RoPE::Algo rope_algo_ = infinilm::layers::RoPE::Algo::GPT_NEOX;
    std::shared_ptr<RopeCache> rope_cache_ = std::make_shared<RopeCache>();
};
} // namespace infinilm::config
