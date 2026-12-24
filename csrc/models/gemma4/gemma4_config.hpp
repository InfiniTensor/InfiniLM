#pragma once

#include <nlohmann/json.hpp>

#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

struct LayerConfig {
    size_t head_dim;
    size_t kv_heads;
    size_t kv_owner;
    size_t window;
    size_t intermediate_size;
    double rope_theta;
    double rotary_factor;
    double rope_factor;
    bool key_equals_value;
};

struct MoeConfig {
    size_t num_experts;
    size_t top_k_experts;
    size_t intermediate_size;
};

struct TextConfig {
    size_t hidden_size;
    size_t vocab_size;
    size_t max_positions;
    size_t query_heads;
    size_t ple_size;
    size_t ple_vocab_size;
    size_t pad_token_id;
    double rms_norm_eps;
    double final_softcap;
    bool attention_bias;
    bool bidirectional_vision;
    std::vector<LayerConfig> layers;
    std::optional<MoeConfig> moe;
};

struct VisionConfig {
    size_t hidden_size;
    size_t intermediate_size;
    size_t num_hidden_layers;
    size_t num_attention_heads;
    size_t num_key_value_heads;
    size_t head_dim;
    size_t patch_size;
    size_t pooling_kernel_size;
    size_t position_embedding_size;
    double rms_norm_eps;
    double rope_theta;
    bool standardize;
    bool use_clipped_linears;
    size_t default_output_length;
};

struct AudioConfig {
    size_t hidden_size;
    size_t num_hidden_layers;
    size_t num_attention_heads;
    size_t output_proj_dims;
    std::array<size_t, 2> subsampling_conv_channels;
    size_t conv_kernel_size;
    size_t attention_chunk_size;
    size_t attention_context_left;
    size_t attention_context_right;
    double attention_logit_cap;
    double attention_invalid_logits_value;
    double gradient_clipping;
    double residual_weight;
    double rms_norm_eps;
    std::string hidden_act;
    bool use_clipped_linears;
};

inline const nlohmann::json &text_config_json(const nlohmann::json &root) {
    const auto &text = root.contains("text_config") ? root.at("text_config") : root;
    if (!text.is_object()) {
        throw std::invalid_argument("Gemma 4 text configuration must be an object");
    }
    return text;
}

inline size_t checked_product(size_t first, size_t second) {
    if (second && first > std::numeric_limits<size_t>::max() / second) {
        throw std::length_error("Gemma 4 tensor dimensions overflow");
    }
    return first * second;
}

inline std::optional<AudioConfig> read_audio_config(const nlohmann::json &root) {
    if (!root.contains("audio_config") || root.at("audio_config").is_null()) {
        return std::nullopt;
    }
    const auto &audio = root.at("audio_config");
    if (!audio.is_object()) {
        throw std::invalid_argument("Gemma 4 audio_config must be an object");
    }
    const auto dimension = [](const nlohmann::json &value, const char *name, bool allow_zero = false) {
        if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() < 0)
            || (!allow_zero && value == 0) || value.get<uint64_t>() > std::numeric_limits<size_t>::max()) {
            throw std::invalid_argument(std::string("Gemma 4 audio has invalid ") + name);
        }
        return value.get<size_t>();
    };
    const auto dim = [&](const char *name, size_t fallback, bool allow_zero = false) {
        const auto iter = audio.find(name);
        return iter == audio.end() ? fallback : dimension(*iter, name, allow_zero);
    };
    const auto channels = audio.value("subsampling_conv_channels", nlohmann::json{128, 32});
    if (!channels.is_array() || channels.size() != 2) {
        throw std::invalid_argument("Gemma 4 audio requires two subsampling convolution channel counts");
    }
    AudioConfig config{
        dim("hidden_size", 1024),
        dim("num_hidden_layers", 12),
        dim("num_attention_heads", 8),
        dim("output_proj_dims", 1536),
        {dimension(channels[0], "subsampling_conv_channels"), dimension(channels[1], "subsampling_conv_channels")},
        dim("conv_kernel_size", 5),
        dim("attention_chunk_size", 12),
        dim("attention_context_left", 13),
        dim("attention_context_right", 0, true),
        audio.value("attention_logit_cap", 50.0),
        audio.value("attention_invalid_logits_value", -1e9),
        audio.value("gradient_clipping", 1e10),
        audio.value("residual_weight", 0.5),
        audio.value("rms_norm_eps", 1e-6),
        audio.value("hidden_act", std::string{"silu"}),
        audio.value("use_clipped_linears", true),
    };
    const auto positive = [](double value) { return std::isfinite(value) && value > 0; };
    if (config.hidden_size % 2 || config.hidden_size % config.num_attention_heads
        || config.subsampling_conv_channels[0] < 4 || config.hidden_act != "silu"
        || !positive(config.attention_logit_cap) || !std::isfinite(config.attention_invalid_logits_value)
        || !positive(config.gradient_clipping) || !std::isfinite(config.residual_weight)
        || !positive(config.rms_norm_eps)) {
        throw std::invalid_argument("Gemma 4 audio has invalid encoder parameters");
    }
    const auto max = std::numeric_limits<size_t>::max();
    if (config.attention_context_right > max - config.attention_context_left
        || config.attention_chunk_size > max - config.attention_context_left - config.attention_context_right) {
        throw std::invalid_argument("Gemma 4 audio attention context is too large");
    }
    (void)checked_product(config.hidden_size, 4);
    (void)checked_product(config.subsampling_conv_channels[0] / 4, config.subsampling_conv_channels[1]);
    return config;
}

inline std::optional<VisionConfig> read_vision_config(const nlohmann::json &root) {
    if (!root.contains("vision_config") || root.at("vision_config").is_null()) {
        return std::nullopt;
    }
    const auto &vision = root.at("vision_config");
    const auto dimension = [&](const char *name) -> size_t {
        const auto &value = vision.at(name);
        if (!value.is_number_integer() || (!value.is_number_unsigned() && value.get<int64_t>() <= 0)
            || !value.get<uint64_t>() || value.get<uint64_t>() > std::numeric_limits<size_t>::max()) {
            throw std::invalid_argument(std::string("Gemma 4 vision has invalid ") + name);
        }
        return value.get<size_t>();
    };
    const auto hidden = dimension("hidden_size");
    const auto heads = dimension("num_attention_heads");
    const auto kv_heads = dimension("num_key_value_heads");
    const auto head_dim = dimension("head_dim");
    const auto eps = vision.value("rms_norm_eps", 1e-6);
    const auto rope = vision.value("rope_parameters", nlohmann::json::object());
    const auto theta = rope.is_null() ? vision.value("rope_theta", 100.0)
                                      : rope.value("rope_theta", vision.value("rope_theta", 100.0));
    if (heads % kv_heads || head_dim % 4 || !std::isfinite(eps) || eps <= 0
        || !std::isfinite(theta) || theta <= 0
        || (vision.contains("attention_bias") && !vision.at("attention_bias").is_null()
            && vision.at("attention_bias").get<bool>())
        || vision.value("hidden_activation", std::string{"gelu_pytorch_tanh"}) != "gelu_pytorch_tanh") {
        throw std::invalid_argument("Gemma 4 vision has unsupported attention, RoPE or activation parameters");
    }
    (void)checked_product(heads, head_dim);
    const auto output_length = vision.contains("default_output_length") && !vision.at("default_output_length").is_null()
                                 ? dimension("default_output_length")
                                 : root.value("vision_soft_tokens_per_image", size_t{280});
    if (!output_length) {
        throw std::invalid_argument("Gemma 4 vision has an invalid default output length");
    }
    return VisionConfig{hidden, dimension("intermediate_size"), dimension("num_hidden_layers"),
                        heads, kv_heads, head_dim, dimension("patch_size"),
                        dimension("pooling_kernel_size"), dimension("position_embedding_size"),
                        eps, theta, vision.value("standardize", false),
                        vision.value("use_clipped_linears", false), output_length};
}

inline TextConfig read_text_config(const nlohmann::json &root) {
    const auto &text = text_config_json(root);
    const auto dimension = [&](const char *key, bool allow_zero = false) -> size_t {
        const auto &value = text.at(key);
        if (!value.is_number_integer()
            || (value.is_number_unsigned() && value.get<uint64_t>() > std::numeric_limits<int64_t>::max())) {
            throw std::invalid_argument(std::string("Gemma 4 requires an integer ") + key);
        }
        const auto number = value.get<int64_t>();
        if (number < (allow_zero ? 0 : 1) || uint64_t(number) > std::numeric_limits<size_t>::max()) {
            throw std::invalid_argument(std::string("Gemma 4 has invalid ") + key);
        }
        return static_cast<size_t>(number);
    };
    const auto positive_finite = [](double value) { return std::isfinite(value) && value > 0; };
    const auto hidden_size = dimension("hidden_size");
    const auto vocab_size = dimension("vocab_size");
    const auto max_positions = dimension("max_position_embeddings");
    const auto query_heads = dimension("num_attention_heads");
    const auto local_kv_heads = dimension("num_key_value_heads");
    const auto local_head_dim = dimension("head_dim");
    const auto global_head_dim = text.contains("global_head_dim") && !text["global_head_dim"].is_null()
                                   ? dimension("global_head_dim")
                                   : local_head_dim;
    const auto depth = dimension("num_hidden_layers");
    const auto intermediate = dimension("intermediate_size");
    const auto window = dimension("sliding_window");
    const auto shared = text.contains("num_kv_shared_layers") ? dimension("num_kv_shared_layers", true) : 0;
    const auto ple_size = text.contains("hidden_size_per_layer_input")
                            ? dimension("hidden_size_per_layer_input", true)
                            : 0;
    const auto ple_vocab_size = ple_size ? dimension("vocab_size_per_layer_input") : 0;
    const auto pad_token_id = text.contains("pad_token_id") && !text["pad_token_id"].is_null()
                                ? dimension("pad_token_id", true)
                                : 0;
    const auto epsilon = text.at("rms_norm_eps").get<double>();
    const auto softcap = text.contains("final_logit_softcapping") && !text["final_logit_softcapping"].is_null()
                           ? text.at("final_logit_softcapping").get<double>()
                           : 0;
    const bool key_equals_value = text.value("attention_k_eq_v", false);
    const auto global_kv_heads = key_equals_value ? dimension("num_global_key_value_heads") : local_kv_heads;
    const auto &types = text.at("layer_types");
    if (!types.is_array() || types.size() != depth || shared >= depth) {
        throw std::invalid_argument("Gemma 4 layer types and shared KV count must match the depth");
    }
    if (local_head_dim % 2 || global_head_dim % 2
        || query_heads % local_kv_heads || query_heads % global_kv_heads) {
        throw std::invalid_argument("Gemma 4 has invalid attention dimensions");
    }
    if (!positive_finite(epsilon) || !std::isfinite(softcap) || softcap < 0
        || pad_token_id >= vocab_size || (ple_size && pad_token_id >= ple_vocab_size)) {
        throw std::invalid_argument("Gemma 4 has invalid normalization, softcap or padding metadata");
    }
    if (text.value("hidden_activation", std::string{"gelu_pytorch_tanh"}) != "gelu_pytorch_tanh") {
        throw std::invalid_argument("Gemma 4 text supports the GELU tanh activation");
    }
    std::optional<MoeConfig> moe;
    if (text.value("enable_moe_block", false)) {
        const auto num_experts = dimension("num_experts");
        const auto top_k_experts = dimension("top_k_experts");
        const auto moe_intermediate = dimension("moe_intermediate_size");
        if (top_k_experts > num_experts) {
            throw std::invalid_argument("Gemma 4 MoE top_k_experts must not exceed num_experts");
        }
        (void)checked_product(num_experts, checked_product(checked_product(2, moe_intermediate), hidden_size));
        moe = MoeConfig{num_experts, top_k_experts, moe_intermediate};
    }
    if (text.contains("use_bidirectional_attention") && text["use_bidirectional_attention"] == "all") {
        throw std::invalid_argument("Gemma 4 bidirectional text attention is unsupported");
    }

    (void)checked_product(hidden_size, vocab_size);
    (void)checked_product(checked_product(depth, ple_size), ple_vocab_size);
    const bool bidirectional_vision = text.contains("use_bidirectional_attention")
                                   && text["use_bidirectional_attention"] == "vision";
    TextConfig result{hidden_size, vocab_size, max_positions, query_heads, ple_size, ple_vocab_size, pad_token_id, epsilon, softcap, text.value("attention_bias", false), bidirectional_vision, {}, moe};
    const size_t first_shared = depth - shared;
    const bool double_wide = text.value("use_double_wide_mlp", false);
    const auto &rope = text.at("rope_parameters");
    std::array<size_t, 2> last_owner{depth, depth};
    result.layers.reserve(depth);
    for (size_t index = 0; index < depth; ++index) {
        const auto type = types.at(index).get<std::string>();
        const bool sliding = type == "sliding_attention";
        if (!sliding && type != "full_attention") {
            throw std::invalid_argument("Gemma 4 has an unknown layer type");
        }
        const auto &parameters = rope.at(type);
        const auto rope_type = parameters.at("rope_type").get<std::string>();
        const auto theta = parameters.at("rope_theta").get<double>();
        const auto rotary_factor = parameters.value("partial_rotary_factor", 1.0);
        const auto rope_factor = parameters.value("factor", 1.0);
        const auto head_dim = sliding ? local_head_dim : global_head_dim;
        if ((rope_type != "default" && rope_type != "proportional")
            || (rope_type == "default" && rotary_factor != 1.0)
            || !positive_finite(theta) || !positive_finite(rope_factor)
            || !positive_finite(rotary_factor) || rotary_factor > 1
            || rotary_factor * static_cast<double>(head_dim / 2) < 1) {
            throw std::invalid_argument("Gemma 4 has invalid RoPE metadata");
        }
        const auto kind = sliding ? 0 : 1;
        if (index < first_shared) {
            last_owner[kind] = index;
        } else if (last_owner[kind] == depth) {
            throw std::invalid_argument("Gemma 4 shared layer requires a preceding KV owner of its type");
        }
        result.layers.push_back({
            head_dim,
            sliding ? local_kv_heads : global_kv_heads,
            last_owner[kind],
            sliding ? window : 0,
            checked_product(intermediate, double_wide && index >= first_shared ? 2 : 1),
            theta,
            rotary_factor,
            rope_factor,
            !sliding && key_equals_value,
        });
    }
    return result;
}

} // namespace infinilm::models::gemma4
