#include "gemma4_unified_config.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace infinilm::models::gemma4_unified {
namespace {

using nlohmann::json;

const char *kLayerSpecsKey = "gemma4_unified_layer_specs";
constexpr size_t kDefaultSlidingWindowPattern = 6;

[[noreturn]] void fail(const std::string &message) {
    throw std::invalid_argument("Gemma4Unified: " + message);
}

int64_t positive_int(const json &object, const char *key, const char *owner) {
    if (!object.contains(key) || !object.at(key).is_number_integer()
        || object.at(key).is_boolean()) {
        fail(std::string(owner) + " requires integer " + key);
    }
    const int64_t value = object.at(key).get<int64_t>();
    if (value <= 0) {
        fail(std::string(owner) + " requires positive " + key);
    }
    return value;
}

double positive_double(const json &object, const char *key, const char *owner) {
    if (!object.contains(key) || !object.at(key).is_number()) {
        fail(std::string(owner) + " requires numeric " + key);
    }
    const double value = object.at(key).get<double>();
    if (!std::isfinite(value) || value <= 0.0) {
        fail(std::string(owner) + " requires finite positive " + key);
    }
    return value;
}

bool optional_bool(const json &object, const char *key, bool fallback) {
    if (!object.contains(key) || object.at(key).is_null()) {
        return fallback;
    }
    if (!object.at(key).is_boolean()) {
        fail(std::string(key) + " must be a boolean");
    }
    return object.at(key).get<bool>();
}

size_t checked_size(int64_t value, const char *key) {
    if (value <= 0 || static_cast<uint64_t>(value) > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        fail(std::string(key) + " is out of range");
    }
    return static_cast<size_t>(value);
}

struct RopeSpec {
    std::string type;
    double theta{0.0};
    double partial_rotary_factor{1.0};
};

RopeSpec parse_rope_spec(const json &params, const char *layer_type,
                         const char *default_type, double default_theta,
                         double default_partial) {
    std::string type = default_type;
    double theta = default_theta;
    double partial = default_partial;
    if (!params.is_null()) {
        if (!params.is_object()) {
            fail(std::string(layer_type) + " rope_parameters must be an object");
        }
        if (params.contains("rope_type") && !params.at("rope_type").is_null()) {
            if (!params.at("rope_type").is_string()) {
                fail(std::string(layer_type) + " rope_type must be a string");
            }
            type = params.at("rope_type").get<std::string>();
        }
        if (params.contains("rope_theta") && !params.at("rope_theta").is_null()) {
            theta = positive_double(params, "rope_theta", layer_type);
        }
        if (params.contains("partial_rotary_factor")
            && !params.at("partial_rotary_factor").is_null()) {
            partial = params.at("partial_rotary_factor").get<double>();
            if (!std::isfinite(partial) || partial <= 0.0 || partial > 1.0) {
                fail(std::string(layer_type)
                     + " partial_rotary_factor must be in (0, 1]");
            }
        }
    }
    if (type != "default" && type != "proportional") {
        fail("unsupported rope_type '" + type + "' for " + layer_type);
    }
    if (type == "default") {
        partial = 1.0;
    }
    return RopeSpec{type, theta, partial};
}

size_t proportional_rotary_dim(size_t head_dim, double partial) {
    // Transformers computes int(partial * head_dim // 2) rotated pairs and
    // returns an encoding sized for 2 * pairs. Match that floor-to-even rule.
    const double raw = std::floor(partial * static_cast<double>(head_dim) / 2.0);
    if (!std::isfinite(raw) || raw <= 0.0
        || raw > static_cast<double>(std::numeric_limits<size_t>::max() / 2)) {
        fail("proportional rope geometry is out of range");
    }
    return static_cast<size_t>(raw) * 2;
}

json read_per_layer_override(const json &per_layer_config, size_t layer_idx,
                             const char *key) {
    if (!per_layer_config.is_object()) {
        return json();
    }
    const std::string index = std::to_string(layer_idx);
    if (!per_layer_config.contains(index)
        || !per_layer_config.at(index).is_object()) {
        return json();
    }
    const json &entry = per_layer_config.at(index);
    if (!entry.contains(key) || entry.at(key).is_null()) {
        return json();
    }
    if (!entry.at(key).is_number_integer() || entry.at(key).is_boolean()) {
        fail("per_layer_config entry " + index + " requires integer " + key);
    }
    return entry.at(key);
}

std::vector<std::string> read_layer_types(const json &config, size_t layers) {
    std::vector<std::string> types;
    if (config.contains("layer_types") && !config.at("layer_types").is_null()) {
        if (!config.at("layer_types").is_array()) {
            fail("layer_types must be an array");
        }
        for (const auto &entry : config.at("layer_types")) {
            if (!entry.is_string()) {
                fail("layer_types entries must be strings");
            }
            types.push_back(entry.get<std::string>());
        }
        if (types.size() != layers) {
            fail("layer_types must match num_hidden_layers");
        }
    } else {
        // Transformers' default Gemma4-Unified pattern is 5 sliding + 1 full.
        types.reserve(layers);
        for (size_t i = 0; i < layers; ++i) {
            types.push_back((i + 1) % kDefaultSlidingWindowPattern
                                ? "sliding_attention"
                                : "full_attention");
        }
    }
    for (const auto &type : types) {
        if (type != "sliding_attention" && type != "full_attention") {
            fail("unsupported layer type '" + type + "'");
        }
    }
    if (types.back() != "full_attention") {
        fail("the last layer must be full_attention");
    }
    return types;
}

void validate_attention_geometry(size_t num_attention_heads,
                                 size_t num_key_value_heads,
                                 size_t head_dim, const char *layer_type,
                                 size_t layer_idx) {
    const std::string context = std::string(layer_type) + " layer "
                              + std::to_string(layer_idx);
    if (head_dim < 2) {
        fail(context + " head_dim must be at least 2");
    }
    if (num_key_value_heads == 0 || num_attention_heads % num_key_value_heads) {
        fail(context + " requires num_attention_heads divisible by KV heads");
    }
    if (num_attention_heads > std::numeric_limits<size_t>::max() / head_dim
        || num_key_value_heads > std::numeric_limits<size_t>::max() / head_dim) {
        fail(context + " head geometry overflows");
    }
}

} // namespace

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config) {
    if (!model_config) {
        fail("configuration is required");
    }
    if (model_config->get<std::string>("model_type") != "gemma4_unified") {
        fail("model_type is not gemma4_unified");
    }

    json &config = model_config->get_config_json();
    if (config.contains("text_config")) {
        if (!config.at("text_config").is_object()) {
            fail("text_config must be an object");
        }
        const json &text_config = config.at("text_config");
        for (auto it = text_config.begin(); it != text_config.end(); ++it) {
            if (!config.contains(it.key())) {
                config[it.key()] = it.value();
            }
        }
    }
    if (!config.contains("dtype") && config.contains("torch_dtype")) {
        config["dtype"] = config["torch_dtype"];
    }
    if (model_config->get_dtype() != infinilm::runtime::DataType::kFloat32
        && model_config->get_dtype() != infinilm::runtime::DataType::kFloat16
        && model_config->get_dtype() != infinilm::runtime::DataType::kBFloat16) {
        fail("text model requires a floating dtype");
    }

    const int64_t hidden_value = positive_int(config, "hidden_size", "text config");
    const size_t hidden = checked_size(hidden_value, "hidden_size");
    const size_t intermediate = checked_size(
        positive_int(config, "intermediate_size", "text config"),
        "intermediate_size");
    const size_t vocab = checked_size(positive_int(config, "vocab_size", "text config"),
                                      "vocab_size");
    const size_t layers_count = checked_size(
        positive_int(config, "num_hidden_layers", "text config"),
        "num_hidden_layers");
    const size_t num_heads = checked_size(
        positive_int(config, "num_attention_heads", "text config"),
        "num_attention_heads");
    const size_t base_kv_heads = checked_size(
        positive_int(config, "num_key_value_heads", "text config"),
        "num_key_value_heads");
    const size_t max_position = checked_size(
        positive_int(config, "max_position_embeddings", "text config"),
        "max_position_embeddings");
    const size_t base_head_dim = config.contains("head_dim")
                                   ? checked_size(
                                         positive_int(config, "head_dim",
                                                      "text config"),
                                         "head_dim")
                                   : hidden / num_heads;
    if (hidden % num_heads) {
        fail("hidden_size must be divisible by num_attention_heads");
    }
    const double rms_norm_eps = positive_double(config, "rms_norm_eps", "text config");
    std::string activation = "gelu_pytorch_tanh";
    if (config.contains("hidden_activation")
        && !config.at("hidden_activation").is_null()) {
        if (!config.at("hidden_activation").is_string()) {
            fail("hidden_activation must be a string");
        }
        activation = config.at("hidden_activation").get<std::string>();
    }
    if (activation != "gelu_pytorch_tanh" && activation != "gelu_tanh") {
        fail("unsupported hidden_activation '" + activation
             + "' (only GELU-tanh is supported)");
    }
    if (optional_bool(config, "attention_bias", false)) {
        fail("attention_bias=true is not supported by this provider");
    }
    if (config.contains("mlp_bias") && !config.at("mlp_bias").is_null()
        && config.at("mlp_bias").get<bool>()) {
        fail("mlp_bias=true is not supported by this provider");
    }
    if (optional_bool(config, "use_double_wide_mlp", false)) {
        fail("use_double_wide_mlp=true is not supported yet");
    }
    if (config.contains("num_kv_shared_layers")
        && !config.at("num_kv_shared_layers").is_null()) {
        if (!config.at("num_kv_shared_layers").is_number_integer()
            || config.at("num_kv_shared_layers").is_boolean()) {
            fail("num_kv_shared_layers must be an integer");
        }
        if (config.at("num_kv_shared_layers").get<int64_t>() != 0) {
            fail("num_kv_shared_layers>0 is not supported yet");
        }
    }
    std::string bidirectional = "vision";
    if (config.contains("use_bidirectional_attention")
        && !config.at("use_bidirectional_attention").is_null()) {
        if (!config.at("use_bidirectional_attention").is_string()) {
            fail("use_bidirectional_attention must be a string or null");
        }
        bidirectional = config.at("use_bidirectional_attention").get<std::string>();
    }
    if (bidirectional != "vision") {
        fail("use_bidirectional_attention='" + bidirectional
             + "' is not supported by the text-only path yet");
    }

    const bool attention_k_eq_v = optional_bool(config, "attention_k_eq_v", false);
    size_t global_head_dim = base_head_dim;
    if (config.contains("global_head_dim")
        && !config.at("global_head_dim").is_null()) {
        global_head_dim = checked_size(
            positive_int(config, "global_head_dim", "text config"),
            "global_head_dim");
    }
    std::optional<size_t> global_kv_heads;
    if (config.contains("num_global_key_value_heads")
        && !config.at("num_global_key_value_heads").is_null()) {
        global_kv_heads = checked_size(
            positive_int(config, "num_global_key_value_heads", "text config"),
            "num_global_key_value_heads");
    }

    const auto layer_types = read_layer_types(config, layers_count);
    const bool has_sliding = std::find(layer_types.begin(), layer_types.end(), "sliding_attention")
                          != layer_types.end();
    int64_t sliding_window = 1024;
    if (config.contains("sliding_window") && !config.at("sliding_window").is_null()) {
        if (!config.at("sliding_window").is_number_integer()
            || config.at("sliding_window").is_boolean()) {
            fail("sliding_window must be an integer");
        }
        sliding_window = config.at("sliding_window").get<int64_t>();
        if (sliding_window <= 0
            || sliding_window
                   > static_cast<int64_t>(std::numeric_limits<int>::max() - 127)) {
            fail("sliding_window is out of range");
        }
    }
    (void)has_sliding;

    json rope_parameters = json::object();
    if (config.contains("rope_parameters") && !config.at("rope_parameters").is_null()) {
        if (!config.at("rope_parameters").is_object()) {
            fail("rope_parameters must be an object");
        }
        rope_parameters = config.at("rope_parameters");
    }
    const json sliding_rope = rope_parameters.contains("sliding_attention")
                                ? rope_parameters.at("sliding_attention")
                                : json();
    const json full_rope = rope_parameters.contains("full_attention")
                             ? rope_parameters.at("full_attention")
                             : json();
    const RopeSpec sliding_rope_spec = parse_rope_spec(sliding_rope, "sliding_attention", "default", 10000.0, 1.0);
    const RopeSpec full_rope_spec = parse_rope_spec(full_rope, "full_attention", "proportional", 1000000.0, 0.25);

    const json per_layer_config = config.contains("per_layer_config") && !config.at("per_layer_config").is_null()
                                    ? config.at("per_layer_config")
                                    : json();

    json specs = json::array();
    for (size_t i = 0; i < layers_count; ++i) {
        const bool sliding = layer_types.at(i) == "sliding_attention";
        size_t head_dim = base_head_dim;
        size_t kv_heads = base_kv_heads;
        if (!sliding) {
            const json head_override = read_per_layer_override(per_layer_config, i, "head_dim");
            if (!head_override.is_null()) {
                head_dim = checked_size(head_override.get<int64_t>(), "head_dim");
            } else {
                head_dim = global_head_dim;
            }
            const json kv_override = read_per_layer_override(per_layer_config, i,
                                                             "num_key_value_heads");
            if (!kv_override.is_null()) {
                kv_heads = checked_size(kv_override.get<int64_t>(), "num_key_value_heads");
            } else if (attention_k_eq_v && global_kv_heads.has_value()) {
                kv_heads = global_kv_heads.value();
            }
        }
        validate_attention_geometry(num_heads, kv_heads, head_dim,
                                    layer_types.at(i).c_str(), i);
        const RopeSpec &rope = sliding ? sliding_rope_spec : full_rope_spec;
        size_t rotary_dim = head_dim;
        if (rope.type == "proportional") {
            rotary_dim = proportional_rotary_dim(head_dim, rope.partial_rotary_factor);
        }
        if (rotary_dim == 0 || rotary_dim % 2 != 0 || rotary_dim > head_dim) {
            fail("layer " + std::to_string(i) + " has invalid rotary_dim");
        }
        specs.push_back(
            json{{"layer_type", layer_types.at(i)},
                 {"head_dim", head_dim},
                 {"num_key_value_heads", kv_heads},
                 {"rotary_dim", rotary_dim},
                 {"rope_theta", rope.theta},
                 {"proportional_rope", rope.type == "proportional"},
                 {"window_left", sliding ? sliding_window - 1 : -1},
                 {"attention_k_eq_v", attention_k_eq_v && !sliding}});
    }
    config[kLayerSpecsKey] = std::move(specs);

    if (config.contains("final_logit_softcapping")
        && !config.at("final_logit_softcapping").is_null()) {
        if (!config.at("final_logit_softcapping").is_number()) {
            fail("final_logit_softcapping must be numeric or null");
        }
        const double softcap = config.at("final_logit_softcapping").get<double>();
        if (!std::isfinite(softcap) || softcap <= 0.0) {
            fail("final_logit_softcapping must be finite and positive");
        }
    }

    // Bound the largest model tensors before construction allocates them.
    const auto multiply = [](size_t a, size_t b) {
        if (b && a > std::numeric_limits<size_t>::max() / b) {
            fail("model tensor size overflows");
        }
        return a * b;
    };
    (void)multiply(hidden, vocab);
    (void)multiply(hidden, intermediate);
    (void)multiply(layers_count, sizeof(void *));
    (void)multiply(max_position, base_head_dim);
    return model_config;
}

Gemma4UnifiedTextSpec parse_gemma4_unified_text_spec(
    const infinilm::config::ModelConfig &model_config) {
    const json &config = model_config.get_config_json();
    if (!config.contains(kLayerSpecsKey) || !config.at(kLayerSpecsKey).is_array()) {
        fail("normalized layer specification is missing");
    }
    Gemma4UnifiedTextSpec spec;
    spec.hidden_size = checked_size(
        positive_int(config, "hidden_size", "text config"), "hidden_size");
    spec.intermediate_size = checked_size(
        positive_int(config, "intermediate_size", "text config"),
        "intermediate_size");
    spec.vocab_size = checked_size(
        positive_int(config, "vocab_size", "text config"), "vocab_size");
    spec.num_hidden_layers = checked_size(
        positive_int(config, "num_hidden_layers", "text config"),
        "num_hidden_layers");
    spec.num_attention_heads = checked_size(
        positive_int(config, "num_attention_heads", "text config"),
        "num_attention_heads");
    spec.max_position_embeddings = checked_size(
        positive_int(config, "max_position_embeddings", "text config"),
        "max_position_embeddings");
    spec.rms_norm_eps = positive_double(config, "rms_norm_eps", "text config");
    spec.dtype = model_config.get_dtype();
    if (config.contains("final_logit_softcapping")
        && !config.at("final_logit_softcapping").is_null()) {
        spec.final_logit_softcapping = config.at("final_logit_softcapping").get<double>();
    }
    spec.hidden_activation = config.value("hidden_activation", "gelu_pytorch_tanh");
    spec.use_bidirectional_attention = config.value("use_bidirectional_attention", "vision");
    const json &specs = config.at(kLayerSpecsKey);
    if (specs.size() != spec.num_hidden_layers) {
        fail("normalized layer specification has the wrong size");
    }
    spec.layers.reserve(specs.size());
    for (const auto &entry : specs) {
        if (!entry.is_object()) {
            fail("normalized layer specification entries must be objects");
        }
        Gemma4UnifiedLayerSpec layer;
        layer.layer_type = entry.at("layer_type").get<std::string>();
        layer.head_dim = checked_size(entry.at("head_dim").get<int64_t>(), "head_dim");
        layer.num_key_value_heads = checked_size(entry.at("num_key_value_heads").get<int64_t>(),
                                                 "num_key_value_heads");
        layer.rotary_dim = checked_size(entry.at("rotary_dim").get<int64_t>(), "rotary_dim");
        layer.rope_theta = entry.at("rope_theta").get<double>();
        layer.proportional_rope = entry.at("proportional_rope").get<bool>();
        layer.window_left = entry.at("window_left").get<int64_t>();
        layer.attention_k_eq_v = entry.at("attention_k_eq_v").get<bool>();
        spec.layers.push_back(std::move(layer));
    }

    if (config.contains("vision_config") && !config.at("vision_config").is_null()) {
        const json &vision = config.at("vision_config");
        if (!vision.is_object()) {
            fail("vision_config must be an object");
        }
        Gemma4UnifiedVisionSpec vision_spec;
        vision_spec.patch_size = checked_size(
            positive_int(vision, "patch_size", "vision_config"), "patch_size");
        vision_spec.model_patch_size = checked_size(
            positive_int(vision, "model_patch_size", "vision_config"),
            "model_patch_size");
        vision_spec.max_soft_tokens = checked_size(
            positive_int(vision, "num_soft_tokens", "vision_config"),
            "num_soft_tokens");
        vision_spec.mm_embed_dim = checked_size(
            positive_int(vision, "mm_embed_dim", "vision_config"),
            "mm_embed_dim");
        vision_spec.posemb_size = checked_size(
            positive_int(vision, "mm_posemb_size", "vision_config"),
            "mm_posemb_size");
        vision_spec.output_proj_dims = checked_size(
            positive_int(vision, "output_proj_dims", "vision_config"),
            "output_proj_dims");
        vision_spec.rms_norm_eps = positive_double(vision, "rms_norm_eps", "vision_config");
        vision_spec.layer_norm_eps = 1e-5; // HuggingFace nn.LayerNorm default.
        if (vision_spec.model_patch_size % vision_spec.patch_size != 0) {
            fail("model_patch_size must be divisible by patch_size");
        }
        vision_spec.pooling_kernel_size = vision_spec.model_patch_size / vision_spec.patch_size;
        if (vision.contains("pooling_kernel_size")
            && !vision.at("pooling_kernel_size").is_null()) {
            const size_t configured = checked_size(
                positive_int(vision, "pooling_kernel_size", "vision_config"),
                "pooling_kernel_size");
            if (configured != vision_spec.pooling_kernel_size) {
                fail("pooling_kernel_size is inconsistent with patch sizes");
            }
        }
        vision_spec.patch_dim = vision_spec.model_patch_size
                              * vision_spec.model_patch_size * 3;
        if (vision_spec.mm_embed_dim != vision_spec.output_proj_dims) {
            fail("vision mm_embed_dim must equal output_proj_dims");
        }
        if (vision_spec.output_proj_dims != spec.hidden_size) {
            fail("vision output_proj_dims must equal text hidden_size");
        }
        vision_spec.image_token_id = checked_size(
            positive_int(config, "image_token_id", "config"), "image_token_id");
        if (config.contains("boi_token_id")
            && !config.at("boi_token_id").is_null()) {
            vision_spec.boi_token_id = checked_size(
                positive_int(config, "boi_token_id", "config"), "boi_token_id");
        }
        if (config.contains("eoi_token_id")
            && !config.at("eoi_token_id").is_null()) {
            vision_spec.eoi_token_id = checked_size(
                positive_int(config, "eoi_token_id", "config"), "eoi_token_id");
        }
        spec.vision = vision_spec;
    }

    if (config.contains("audio_config") && !config.at("audio_config").is_null()) {
        const json &audio = config.at("audio_config");
        if (!audio.is_object()) {
            fail("audio_config must be an object");
        }
        Gemma4UnifiedAudioSpec audio_spec;
        audio_spec.audio_embed_dim = checked_size(
            positive_int(audio, "audio_embed_dim", "audio_config"),
            "audio_embed_dim");
        audio_spec.output_proj_dims = checked_size(
            positive_int(audio, "output_proj_dims", "audio_config"),
            "output_proj_dims");
        audio_spec.rms_norm_eps = positive_double(audio, "rms_norm_eps", "audio_config");
        if (audio_spec.audio_embed_dim != audio_spec.output_proj_dims) {
            fail("audio audio_embed_dim must equal output_proj_dims");
        }
        audio_spec.audio_token_id = checked_size(
            positive_int(config, "audio_token_id", "config"), "audio_token_id");
        if (config.contains("boa_token_id")
            && !config.at("boa_token_id").is_null()) {
            audio_spec.boa_token_id = checked_size(
                positive_int(config, "boa_token_id", "config"), "boa_token_id");
        }
        const char *eoa_key = config.contains("eoa_token_index")
                                ? "eoa_token_index"
                                : "eoa_token_id";
        if (config.contains(eoa_key) && !config.at(eoa_key).is_null()) {
            audio_spec.eoa_token_id = checked_size(
                positive_int(config, eoa_key, "config"), eoa_key);
        }
        spec.audio = audio_spec;
    }
    return spec;
}

} // namespace infinilm::models::gemma4_unified
