#include "quant_config.hpp"
#include <stdexcept>

namespace infinilm::config {
QuantConfig::WeightLayout QuantConfig::weight_layout(const nlohmann::json &config) {
    const auto quant = config.value("quantization_config", nlohmann::json{});
    if (!quant.is_object()) {
        return {};
    }
    const auto method = quant.value("quant_method", "");
    if (method == "smoothquant" && quant.value("bits", 0) == 8) {
        return {8, true};
    }
    if (method != "compressed-tensors") {
        return {};
    }
    if (config.contains("expert_weight_bits") && config.contains("wo_a_weight_dtype")) {
        const auto bits = config.at("expert_weight_bits").get<int>();
        const auto dtype = config.at("wo_a_weight_dtype").get<std::string>();
        if ((bits != 4 && bits != 8) || (dtype != "BF16" && dtype != "I8")) {
            throw std::invalid_argument("Unsupported DeepSeek V4 expert or wo_a storage");
        }
        return {bits, dtype == "I8"};
    }
    throw std::invalid_argument("DeepSeek V4 needs expert weight width and wo_a dtype from checkpoint metadata");
}

QuantConfig::QuantConfig(const nlohmann::json &json) : quantization_config(json) {
    this->quantization_method = create_quantization_method();
}

std::shared_ptr<infinilm::quantization::BaseQuantization>
QuantConfig::get_quantization_method() const {
    return quantization_method ? quantization_method : create_quantization_method();
}

std::shared_ptr<infinilm::quantization::BaseQuantization>
QuantConfig::create_quantization_method() const {
    if (quantization_config.is_null()) {
        return std::make_shared<infinilm::quantization::NoneQuantization>(quantization_config); // Default case if no matching scheme
    }

    if (!quantization_config.is_object() || !quantization_config.contains("quant_method")
        || !quantization_config.at("quant_method").is_string()
        || quantization_config.at("quant_method").get<std::string>().empty()) {
        throw std::invalid_argument(
            "quantization_config must be null or an object with a nonempty string quant_method");
    }

    const std::string quant_method = quantization_config.at("quant_method").get<std::string>();

    if (quant_method == "compressed-tensors") {
        return std::make_shared<infinilm::quantization::CompressedTensors>(quantization_config);
    } else if (quant_method == "awq" || quant_method == "gptq") {
        const bool awq = quant_method == "awq";
        const std::string name = awq ? "AWQ" : "GPTQ";
        const auto require_value = [&](const char *key, const char *alias, int expected) {
            if (!quantization_config.contains(key) && !quantization_config.contains(alias)) {
                throw std::invalid_argument(name + " requires explicit " + key);
            }
            for (const auto *field : {key, alias}) {
                if (quantization_config.contains(field)
                    && (!quantization_config.at(field).is_number_integer()
                        || quantization_config.at(field).get<int64_t>() != expected)) {
                    throw std::invalid_argument(name + " unsupported or conflicting " + field);
                }
            }
        };
        require_value("bits", "w_bit", 4);
        if (awq && (!quantization_config.contains("version") || (quantization_config.at("version") != "GEMM" && quantization_config.at("version") != "gemm") || !quantization_config.contains("zero_point") || quantization_config.at("zero_point") != true)) {
            throw std::invalid_argument("AWQ requires GEMM packing and zero_point=true");
        }
        if (!awq && (!quantization_config.contains("sym") || quantization_config.at("sym") != true || !quantization_config.contains("checkpoint_format") || quantization_config.at("checkpoint_format") != "gptq")) {
            throw std::invalid_argument("GPTQ requires sym=true, checkpoint_format=gptq");
        }
        if (quantization_config.contains("modules_to_not_convert")
            && !quantization_config.at("modules_to_not_convert").is_null()
            && quantization_config.at("modules_to_not_convert") != nlohmann::json::array()
            && quantization_config.at("modules_to_not_convert") != nlohmann::json::array({"lm_head"})) {
            throw std::invalid_argument(name + " only permits the existing dense lm_head exemption");
        }
        for (const char *key : {"modules_to_not_quantize", "modules_to_skip", "skip_modules",
                                "modules_to_fuse", "packing_format"}) {
            if (quantization_config.contains(key) && !quantization_config.at(key).is_null()
                && !quantization_config.at(key).empty()) {
                throw std::invalid_argument(name + " custom configuration is unsupported: " + key);
            }
        }
        if (!awq && quantization_config.contains("modules_in_block_to_quantize")
            && !quantization_config.at("modules_in_block_to_quantize").is_null()
            && !quantization_config.at("modules_in_block_to_quantize").empty()) {
            throw std::invalid_argument("GPTQ custom configuration is unsupported: modules_in_block_to_quantize");
        }
        if ((quantization_config.contains("quantize_lm_head") && quantization_config.at("quantize_lm_head") != false)
            || (awq && quantization_config.contains("checkpoint_format")
                && quantization_config.at("checkpoint_format") != "awq"
                && quantization_config.at("checkpoint_format") != "GEMM"
                && quantization_config.at("checkpoint_format") != "gemm")) {
            throw std::invalid_argument(name + " fused/custom packing or quantized lm_head is unsupported");
        }
        if (awq) {
            return std::make_shared<infinilm::quantization::AWQ>(quantization_config);
        }
        return std::make_shared<infinilm::quantization::GPTQ>(quantization_config);
    } else if (quant_method == "fp8") {
        return std::make_shared<infinilm::quantization::BlockFp8>(quantization_config);
    } else if (quant_method == "quark") {
        throw std::runtime_error(
            "MXFP4 quantization is unsupported because InfiniLM has no InfiniOps-backed MXFP4 execution path.");
    } else {
        throw std::invalid_argument("Unsupported quantization method: " + quant_method);
    }
}
} // namespace infinilm::config
