#pragma once

// Gemma4Unified C++ adapter -- configuration post-processing.
// Model-type names intentionally match /data/gemma-4-12B-it/config.json:
//   "gemma4_unified" (top) / "gemma4_unified_text" (text_config).
//
// NOTE ON CHECKPOINT GEOMETRY (measured from the real 23.9GB safetensors,
// see gemma4_checkpoint实测结构_重大修正.md):
//   * sliding layers (i%6 != 0 and i != 47): head_dim 256, 8 KV heads,
//     q_proj [4096,3840], k/v_proj [2048,3840], o_proj [3840,4096], has v_proj
//   * full layers (i%6 == 0, plus layer 47): head_dim 512, 1 KV head,
//     q_proj [8192,3840], k_proj [512,3840], NO v_proj (attention_k_eq_v),
//     o_proj [3840,8192]
//   * num_kv_shared_layers == 0 in the real weights -> no KV sharing.
// The generic framework helpers cannot express per-layer head_dim, so this
// config exposes helpers that the custom attention/decoder consult by index.

#include "../../config/model_config.hpp"
#include "../../models/models_registry.hpp"

#include <cstddef>
#include <memory>
#include <stdexcept>
#include <string>

namespace infinilm::models::gemma4_unified {

struct Gemma4LayerGeometry {
    size_t head_dim;
    size_t num_kv_heads;
    bool sliding;
    bool k_eq_v;   // true => no v_proj in checkpoint; v = k
};

class Gemma4TextConfig {
public:
    explicit Gemma4TextConfig(std::shared_ptr<config::ModelConfig> cfg)
        : cfg_(std::move(cfg)) {}

    size_t hidden_size() const { return cfg_->get<size_t>("hidden_size"); }
    size_t vocab_size() const { return cfg_->get<size_t>("vocab_size"); }
    size_t num_layers() const { return cfg_->get<size_t>("num_hidden_layers"); }
    size_t num_heads() const { return cfg_->get<size_t>("num_attention_heads"); }
    size_t intermediate_size() const { return cfg_->get<size_t>("intermediate_size"); }
    double rms_norm_eps() const { return cfg_->get<double>("rms_norm_eps"); }
    double final_logit_softcapping() const {
        return cfg_->get_or<double>("final_logit_softcapping", 0.0);
    }
    size_t sliding_window() const {
        return cfg_->get_or<size_t>("sliding_window", 1024);
    }
    bool attention_k_eq_v() const {
        return cfg_->get_or<bool>("attention_k_eq_v", true);
    }
    double embedding_scale() const {
        // HF uses hidden_size**0.5 (downcast to bf16, i.e. 61.97...).
        // The remapper already scales embed_tokens at load time, so C++
        // forward must NOT apply it again.
        return 1.0;
    }

    Gemma4LayerGeometry geometry(size_t layer_idx) const {
        const auto &types = cfg_->get_config_json().value(
            "layer_types", nlohmann::json::array());
        bool sliding = true;
        if (types.is_array() && layer_idx < types.size() && types[layer_idx].is_string()) {
            sliding = types[layer_idx].get<std::string>() == "sliding_attention";
        } else {
            sliding = (layer_idx % 6 != 0) && (layer_idx + 1 != num_layers());
        }
        if (sliding) {
            return {cfg_->get_or<size_t>("head_dim", 256),
                    cfg_->get_or<size_t>("num_key_value_heads", 8), true, false};
        }
        return {cfg_->get_or<size_t>("global_head_dim", 512),
                cfg_->get_or<size_t>("num_global_key_value_heads", 1),
                false, attention_k_eq_v()};
    }

    // RoPE parameters per layer type (from config.json rope_parameters).
    double rope_theta(size_t layer_idx) const {
        return geometry(layer_idx).sliding ? 10000.0 : 1000000.0;
    }
    double partial_rotary_factor(size_t layer_idx) const {
        return geometry(layer_idx).sliding ? 1.0 : 0.25;
    }
    bool proportional_rope(size_t layer_idx) const {
        return !geometry(layer_idx).sliding;
    }

    const std::shared_ptr<config::ModelConfig> &raw() const { return cfg_; }

private:
    std::shared_ptr<config::ModelConfig> cfg_;
};

// Config creator: validate model_type and backfill the fields the framework's
// dense metadata validator expects.  head_dim==256 is the sliding value;
// full layers are handled explicitly by Gemma4LayerGeometry.
std::shared_ptr<config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<config::ModelConfig> model_config);
std::shared_ptr<config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
