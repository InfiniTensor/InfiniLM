#include "gemma4_checkpoint.hpp"
#include <algorithm>
#include <sstream>
#include <stdexcept>

namespace infinilm::models::gemma4 {

namespace {

void add_clipped_linear_keys(std::unordered_set<std::string> &keys, const std::string &prefix, bool clipped) {
    keys.insert(prefix + ".linear.weight");
    if (clipped) {
        keys.insert(prefix + ".input_min");
        keys.insert(prefix + ".input_max");
        keys.insert(prefix + ".output_min");
        keys.insert(prefix + ".output_max");
    }
}

} // namespace

// 按配置开关生成语言主干预期权重集合（含 tie_word_embeddings 无 lm_head、KV 共享省 K/V、k_eq_v 省 v_proj）
std::unordered_set<std::string> expected_text_weight_keys(const Gemma4Config &cfg) {
    std::unordered_set<std::string> keys;
    const auto &tc = cfg.text;

    keys.insert("model.language_model.embed_tokens.weight");
    keys.insert("model.language_model.norm.weight");

    if (tc.hidden_size_per_layer_input > 0) {
        keys.insert("model.language_model.embed_tokens_per_layer.weight");
        keys.insert("model.language_model.per_layer_model_projection.weight");
        keys.insert("model.language_model.per_layer_projection_norm.weight");
    }

    for (size_t i = 0; i < tc.num_hidden_layers; ++i) {
        const std::string p = "model.language_model.layers." + std::to_string(i);
        keys.insert(p + ".layer_scalar");
        keys.insert(p + ".input_layernorm.weight");
        keys.insert(p + ".post_attention_layernorm.weight");
        keys.insert(p + ".pre_feedforward_layernorm.weight");
        keys.insert(p + ".post_feedforward_layernorm.weight");

        keys.insert(p + ".self_attn.q_proj.weight");
        keys.insert(p + ".self_attn.q_norm.weight");
        keys.insert(p + ".self_attn.o_proj.weight");
        if (!tc.is_kv_shared(i)) {
            keys.insert(p + ".self_attn.k_proj.weight");
            keys.insert(p + ".self_attn.k_norm.weight");
            if (!tc.layer_k_eq_v(i)) {
                keys.insert(p + ".self_attn.v_proj.weight");
            }
        }

        keys.insert(p + ".mlp.gate_proj.weight");
        keys.insert(p + ".mlp.up_proj.weight");
        keys.insert(p + ".mlp.down_proj.weight");

        if (tc.hidden_size_per_layer_input > 0) {
            keys.insert(p + ".per_layer_input_gate.weight");
            keys.insert(p + ".per_layer_projection.weight");
            keys.insert(p + ".post_per_layer_input_norm.weight");
        }

        if (tc.enable_moe_block) {
            keys.insert(p + ".router.proj.weight");
            keys.insert(p + ".router.scale");
            keys.insert(p + ".router.per_expert_scale");
            keys.insert(p + ".experts.gate_up_proj");
            keys.insert(p + ".experts.down_proj");
            keys.insert(p + ".pre_feedforward_layernorm_2.weight");
            keys.insert(p + ".post_feedforward_layernorm_1.weight");
            keys.insert(p + ".post_feedforward_layernorm_2.weight");
        }
    }
    return keys;
}

// 视觉编码器预期权重集合（全 4 款线性层统一带 .linear.weight 后缀）
std::unordered_set<std::string> expected_vision_weight_keys(const Gemma4Config &cfg) {
    std::unordered_set<std::string> keys;
    if (!cfg.vision.enabled) {
        return keys;
    }
    const auto &vc = cfg.vision;
    keys.insert("model.embed_vision.embedding_projection.weight");
    keys.insert("model.vision_tower.patch_embedder.input_proj.weight");
    keys.insert("model.vision_tower.patch_embedder.position_embedding_table");
    if (vc.standardize) {
        keys.insert("model.vision_tower.std_bias");
        keys.insert("model.vision_tower.std_scale");
    }
    for (size_t i = 0; i < vc.num_hidden_layers; ++i) {
        const std::string p = "model.vision_tower.encoder.layers." + std::to_string(i);
        keys.insert(p + ".input_layernorm.weight");
        keys.insert(p + ".post_attention_layernorm.weight");
        keys.insert(p + ".pre_feedforward_layernorm.weight");
        keys.insert(p + ".post_feedforward_layernorm.weight");
        keys.insert(p + ".self_attn.q_norm.weight");
        keys.insert(p + ".self_attn.k_norm.weight");
        for (const char *sub : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
                                "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"}) {
            add_clipped_linear_keys(keys, p + "." + sub, vc.use_clipped_linears);
        }
    }
    return keys;
}

// 音频编码器预期权重集合（31B/26B-A4B 返回空集，防止误加载）
std::unordered_set<std::string> expected_audio_weight_keys(const Gemma4Config &cfg) {
    std::unordered_set<std::string> keys;
    if (!cfg.audio.enabled) {
        return keys;
    }
    const auto &ac = cfg.audio;
    keys.insert("model.embed_audio.embedding_projection.weight");
    keys.insert("model.audio_tower.subsample_conv_projection.layer0.conv.weight");
    keys.insert("model.audio_tower.subsample_conv_projection.layer0.norm.weight");
    keys.insert("model.audio_tower.subsample_conv_projection.layer1.conv.weight");
    keys.insert("model.audio_tower.subsample_conv_projection.layer1.norm.weight");
    keys.insert("model.audio_tower.subsample_conv_projection.input_proj_linear.weight");
    keys.insert("model.audio_tower.output_proj.weight");
    keys.insert("model.audio_tower.output_proj.bias");

    for (size_t i = 0; i < ac.num_hidden_layers; ++i) {
        const std::string p = "model.audio_tower.layers." + std::to_string(i);
        for (const char *ffn : {"feed_forward1", "feed_forward2"}) {
            keys.insert(p + "." + ffn + ".pre_layer_norm.weight");
            keys.insert(p + "." + ffn + ".post_layer_norm.weight");
            add_clipped_linear_keys(keys, p + "." + ffn + ".ffw_layer_1", ac.use_clipped_linears);
            add_clipped_linear_keys(keys, p + "." + ffn + ".ffw_layer_2", ac.use_clipped_linears);
        }
        keys.insert(p + ".lconv1d.pre_layer_norm.weight");
        keys.insert(p + ".lconv1d.conv_norm.weight");
        keys.insert(p + ".lconv1d.depthwise_conv1d.weight");
        add_clipped_linear_keys(keys, p + ".lconv1d.linear_start", ac.use_clipped_linears);
        add_clipped_linear_keys(keys, p + ".lconv1d.linear_end", ac.use_clipped_linears);

        keys.insert(p + ".norm_pre_attn.weight");
        keys.insert(p + ".norm_post_attn.weight");
        keys.insert(p + ".norm_out.weight");
        for (const char *sub : {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.post"}) {
            add_clipped_linear_keys(keys, p + "." + sub, ac.use_clipped_linears);
        }
        keys.insert(p + ".self_attn.relative_k_proj.weight");
        keys.insert(p + ".self_attn.per_dim_scale");
    }
    return keys;
}

std::unordered_set<std::string> expected_all_weight_keys(const Gemma4Config &cfg) {
    auto keys = expected_text_weight_keys(cfg);
    auto v = expected_vision_weight_keys(cfg);
    auto a = expected_audio_weight_keys(cfg);
    keys.insert(v.begin(), v.end());
    keys.insert(a.begin(), a.end());
    return keys;
}

void validate_checkpoint_keys(const Gemma4Config &cfg,
                              const std::unordered_set<std::string> &actual_keys,
                              bool text_only) {
    const auto expected = text_only ? expected_text_weight_keys(cfg) : expected_all_weight_keys(cfg);
    std::vector<std::string> missing;
    for (const auto &k : expected) {
        if (actual_keys.find(k) == actual_keys.end()) {
            missing.push_back(k);
        }
    }
    std::vector<std::string> unexpected;
    if (!text_only) {
        for (const auto &k : actual_keys) {
            if (expected.find(k) == expected.end()) {
                unexpected.push_back(k);
            }
        }
    }
    if (!missing.empty() || !unexpected.empty()) {
        std::ostringstream oss;
        oss << "Gemma4 checkpoint validation failed:";
        if (!missing.empty()) {
            std::sort(missing.begin(), missing.end());
            oss << " missing=" << missing.size() << " (e.g. " << missing.front() << ")";
        }
        if (!unexpected.empty()) {
            std::sort(unexpected.begin(), unexpected.end());
            oss << " unexpected=" << unexpected.size() << " (e.g. " << unexpected.front() << ")";
        }
        throw std::runtime_error(oss.str());
    }
}

} // namespace infinilm::models::gemma4
