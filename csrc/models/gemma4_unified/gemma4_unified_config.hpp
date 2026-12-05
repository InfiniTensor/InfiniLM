#pragma once

#include "../../config/model_config.hpp"
#include "runtime/dtype.hpp"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace infinilm::models::gemma4_unified {

// One decoder layer's resolved attention geometry. Values are derived from the
// HuggingFace Gemma4UnifiedTextConfig (text_config) in
// create_gemma4_unified_model_config, including the per-layer head_dim and KV
// head overrides used by the full-attention layers.
struct Gemma4UnifiedLayerSpec {
    std::string layer_type; // "sliding_attention" or "full_attention"
    size_t head_dim{0};
    size_t num_key_value_heads{0};
    size_t rotary_dim{0};
    double rope_theta{0.0};
    bool proportional_rope{false};
    int64_t window_left{-1};
    bool attention_k_eq_v{false};
};

struct Gemma4UnifiedVisionSpec {
    size_t patch_size{0};
    size_t model_patch_size{0};
    size_t pooling_kernel_size{0};
    size_t max_soft_tokens{0};
    size_t patch_dim{0};
    size_t mm_embed_dim{0};
    size_t posemb_size{0};
    size_t output_proj_dims{0};
    double layer_norm_eps{1e-5};
    double rms_norm_eps{0.0};
    size_t image_token_id{0};
    size_t boi_token_id{0};
    size_t eoi_token_id{0};
};

struct Gemma4UnifiedAudioSpec {
    size_t audio_embed_dim{0};
    size_t output_proj_dims{0};
    double rms_norm_eps{0.0};
    size_t audio_token_id{0};
    std::optional<size_t> boa_token_id;
    std::optional<size_t> eoa_token_id;
};

struct Gemma4UnifiedTextSpec {
    size_t hidden_size{0};
    size_t intermediate_size{0};
    size_t vocab_size{0};
    size_t num_hidden_layers{0};
    size_t num_attention_heads{0};
    size_t max_position_embeddings{0};
    double rms_norm_eps{0.0};
    infinilm::runtime::DataType dtype{infinilm::runtime::DataType::kFloat32};
    std::optional<double> final_logit_softcapping;
    std::string hidden_activation;
    std::string use_bidirectional_attention;
    std::optional<Gemma4UnifiedVisionSpec> vision;
    std::optional<Gemma4UnifiedAudioSpec> audio;
    std::vector<Gemma4UnifiedLayerSpec> layers;
};

// Parses the normalized config produced by create_gemma4_unified_model_config.
// Throws if the config creator has not run or the derived layer table is
// invalid.
Gemma4UnifiedTextSpec parse_gemma4_unified_text_spec(
    const infinilm::config::ModelConfig &model_config);

// Flattens text_config into the top level, validates the Gemma4-Unified text
// geometry, and injects the per-layer attention table used by the model.
std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_unified_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4_unified
