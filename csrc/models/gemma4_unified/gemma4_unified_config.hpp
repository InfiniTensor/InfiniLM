#pragma once

#include "../../config/model_config.hpp"

#include <memory>
#include <vector>

namespace infinilm::models::gemma4_unified {

/**
 * Per-decoder-layer geometry and RoPE parameters derived from the HuggingFace
 * `Gemma4UnifiedTextConfig`.  Gemma 4 uses a different head dimension and RoPE
 * parameterisation for sliding and full-attention layers, so these values are
 * materialised once during config preparation and consumed by the attention
 * and text modules.
 */
struct LayerGeometry {
    size_t head_dim{0};
    size_t num_key_value_heads{0};
    size_t rotary_dim{0};
    double rope_theta{10000.0};
    int64_t window_left{-1}; // -1 means full attention, otherwise causal left window.
    bool sliding{false};
    // Full-attention layers with `attention_k_eq_v` reuse the raw K projection
    // as V (HF sets v_proj=None); V is normalised by the scale-less V-norm.
    bool k_eq_v{false};
};

/** Parse the materialised `infinilm_layer_config` array. */
std::vector<LayerGeometry> layer_geometries(const std::shared_ptr<infinilm::config::ModelConfig> &model_config);

/**
 * Normalise a nested `gemma4_unified` config.json in place:
 * flatten `text_config`, derive head dimensions / layer types / per-layer RoPE
 * settings, and build `infinilm_layer_config` for the decoder stack.
 */
std::shared_ptr<infinilm::config::ModelConfig> prepare_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

/** `ConfigCreator` entry: validates model_type before normalisation. */
std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

/** Config-only handler for the nested text config (model_type `gemma4_unified_text`). */
std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
