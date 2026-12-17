#pragma once

#include "../../config/model_config.hpp"
#include <cstddef>
#include <memory>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

struct Gemma4LayerSpec {
    std::string layer_type;
    size_t head_dim = 0;
    size_t num_kv_heads = 0;
    size_t intermediate_size = 0;
    bool kv_shared = false;
    size_t kv_producer_layer = 0;
    bool has_v_proj = true;
};

struct Gemma4VisionSpec {
    bool present = false;
    size_t hidden_size = 0;
    size_t intermediate_size = 0;
    size_t num_layers = 0;
    size_t num_heads = 0;
    size_t head_dim = 0;
    size_t patch_size = 16;
    size_t pooling_kernel_size = 3;
    size_t position_embedding_size = 0;
    double rms_norm_eps = 1e-6;
    double rope_theta = 100.0;
    bool standardize = false;
    bool use_clipped_linears = false;
    std::string hidden_activation = "gelu_pytorch_tanh";
};

struct Gemma4AudioSpec {
    bool present = false;
    size_t hidden_size = 0;
    size_t num_layers = 0;
    size_t num_heads = 0;
    size_t head_dim = 0;
    size_t subsampling_conv_channels_0 = 128;
    size_t subsampling_conv_channels_1 = 32;
    size_t output_proj_dims = 0;
    size_t attention_chunk_size = 12;
    size_t attention_context_left = 13;
    size_t attention_context_right = 0;
    size_t conv_kernel_size = 5;
    double rms_norm_eps = 1e-6;
    double residual_weight = 0.5;
    double attention_logit_cap = 50.0;
    double attention_invalid_logits_value = -1e9;
    double gradient_clipping = 1e10;
    bool use_clipped_linears = false;
    std::string hidden_act = "silu";
};

struct Gemma4Spec {
    size_t num_hidden_layers = 0;
    size_t num_attention_heads = 0;
    size_t hidden_size = 0;
    size_t vocab_size = 0;
    size_t max_position_embeddings = 0;
    size_t sliding_window = 0;
    size_t ple_dim = 0;
    size_t vocab_size_per_layer_input = 0;
    size_t pad_token_id = 0;
    size_t image_token_id = 0;
    size_t audio_token_id = 0;
    Gemma4VisionSpec vision;
    Gemma4AudioSpec audio;
    bool use_ple = false;
    bool enable_moe = false;
    size_t num_experts = 0;
    size_t top_k_experts = 0;
    size_t moe_intermediate_size = 0;
    bool attention_bias = false;
    bool tie_word_embeddings = true;
    double rms_norm_eps = 1e-6;
    double final_logit_softcapping = 0.0;
    std::vector<Gemma4LayerSpec> layers;
};

Gemma4Spec parse_gemma4_spec(const infinilm::config::ModelConfig &model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4
