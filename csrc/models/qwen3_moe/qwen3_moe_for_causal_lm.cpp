#include "qwen3_moe_for_causal_lm.hpp"
#include "../models_registry.hpp"

#include <cmath>
#include <cstdint>
#include <limits>
#include <set>
#include <stdexcept>
#include <string>

namespace infinilm::models::qwen3_moe {

std::shared_ptr<infinilm::config::ModelConfig> create_qwen3_moe_model_config(std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    const std::string model_type = model_config->get<std::string>("model_type");
    if ("qwen3_moe" != model_type) {
        throw std::runtime_error("create_qwen3_moe_model_config: model_type is not qwen3_moe");
    }
    const auto &json = model_config->get_config_json();
    const auto scheme = model_config->get_quant_scheme();
    if (scheme == quantization::QuantScheme::COMPRESSED_TENSOR_W8A8I8) {
        const auto &quant = json.at("quantization_config");
        const auto &groups = quant.at("config_groups");
        if (groups.size() != 1 || groups.begin()->at("targets") != nlohmann::json::array({"Linear"})
            || !quant.value("kv_cache_scheme", nlohmann::json{}).is_null()
            || !quant.value("transform_config", nlohmann::json{}).empty()
            || !quant.value("sparsity_config", nlohmann::json{}).empty()) {
            throw std::invalid_argument("Qwen3 MoE W8A8 requires channel-quantized linear projections with dense KV cache.");
        }
        std::set<std::string> dense_modules{"lm_head"};
        for (int64_t i = 0; i < model_config->get<int64_t>("num_hidden_layers"); ++i) {
            dense_modules.insert("model.layers." + std::to_string(i) + ".mlp.gate");
        }
        if (quant.value("ignore", std::set<std::string>{}) != dense_modules) {
            throw std::invalid_argument("Qwen3 MoE W8A8 requires dense routers and a dense output head.");
        }
    } else if (scheme != quantization::QuantScheme::NONE) {
        throw std::invalid_argument("Unsupported Qwen3 MoE quantization scheme.");
    }
    if ((json.contains("decoder_sparse_step") && model_config->get<int64_t>("decoder_sparse_step") != 1)
        || (json.contains("mlp_only_layers") && (!json.at("mlp_only_layers").is_array() || !json.at("mlp_only_layers").empty()))) {
        throw std::invalid_argument("Qwen3MoE requires decoder_sparse_step=1 and empty mlp_only_layers");
    }
    for (const char *key : {"hidden_size", "vocab_size", "num_hidden_layers", "head_dim", "num_attention_heads", "num_key_value_heads", "num_experts", "num_experts_per_tok", "moe_intermediate_size"}) {
        if (model_config->get<int64_t>(key) <= 0) {
            throw std::invalid_argument("Qwen3MoE Factory requires positive dimensions");
        }
    }
    const size_t experts = model_config->get<size_t>("num_experts");
    const size_t topk = model_config->get<size_t>("num_experts_per_tok");
    const size_t hidden = model_config->get<size_t>("hidden_size");
    const size_t mid = model_config->get<size_t>("moe_intermediate_size");
    const size_t heads = model_config->get<size_t>("num_attention_heads");
    const size_t kv_heads = model_config->get<size_t>("num_key_value_heads");
    const size_t head_dim = model_config->get<size_t>("head_dim");
    const size_t index_limit = static_cast<size_t>(std::numeric_limits<int32_t>::max());
    if (topk > experts || heads % kv_heads != 0
        || hidden > index_limit || mid > index_limit / 2
        || heads > index_limit / head_dim
        || hidden > std::numeric_limits<size_t>::max() / experts / 2 / mid / sizeof(uint16_t)) {
        throw std::invalid_argument("Qwen3MoE Factory configuration geometry is invalid");
    }
    if (json.contains("moe_align_block_size")) {
        const auto block = model_config->get<int64_t>("moe_align_block_size");
        if (block <= 0 || block > std::numeric_limits<int32_t>::max()) {
            throw std::invalid_argument("Qwen3MoE requires positive int32 moe_align_block_size");
        }
    }
    (void)model_config->get<bool>("norm_topk_prob");
    const double epsilon = model_config->get<double>("rms_norm_eps");
    if (!std::isfinite(epsilon) || epsilon <= 0.0) {
        throw std::invalid_argument("Qwen3MoE Factory requires finite positive rms_norm_eps");
    }
    return model_config;
}

} // namespace infinilm::models::qwen3_moe

namespace {
INFINILM_REGISTER_EXPLICIT_CAUSAL_LM_MODEL(
    qwen3_moe,
    infinilm::models::qwen3_moe::Qwen3MoeForCausalLM,
    infinilm::models::qwen3_moe::create_qwen3_moe_model_config);
} // namespace
