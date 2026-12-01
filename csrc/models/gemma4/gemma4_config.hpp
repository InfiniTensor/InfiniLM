#pragma once

// Gemma 4 统一配置驱动数据结构（覆盖 E2B / E4B / 31B / 26B-A4B，不含 gemma4_unified）

#include "../../config/model_config.hpp"
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace infinilm::models::gemma4 {

struct Gemma4RopeParams {
    std::string rope_type{"default"};
    double rope_theta{10000.0};
    double partial_rotary_factor{1.0};
};

// 语言主干配置：涵盖 Hybrid Attention、p-RoPE、KV 跨层共享、双倍宽 MLP、PLE 与 MoE 开关
struct Gemma4TextConfig {
    size_t vocab_size{262144};
    size_t vocab_size_per_layer_input{262144};
    size_t hidden_size{0};
    size_t intermediate_size{0};
    size_t num_hidden_layers{0};
    size_t num_attention_heads{0};
    size_t num_key_value_heads{0};
    size_t num_global_key_value_heads{0};
    size_t head_dim{256};
    size_t global_head_dim{512};
    size_t sliding_window{512};
    size_t num_kv_shared_layers{0};
    size_t max_position_embeddings{131072};
    size_t hidden_size_per_layer_input{0};

    bool attention_bias{false};
    bool attention_k_eq_v{false};
    bool tie_word_embeddings{true};
    bool use_double_wide_mlp{false};
    bool enable_moe_block{false};

    size_t num_experts{0};
    size_t top_k_experts{0};
    size_t moe_intermediate_size{0};

    double rms_norm_eps{1e-6};
    double final_logit_softcapping{30.0};
    std::string hidden_activation{"gelu_pytorch_tanh"};
    std::string use_bidirectional_attention;

    std::vector<std::string> layer_types;
    Gemma4RopeParams rope_sliding;
    Gemma4RopeParams rope_full;

    size_t first_kv_shared_layer_idx() const {
        return num_hidden_layers > num_kv_shared_layers ? (num_hidden_layers - num_kv_shared_layers) : 0;
    }
    bool is_sliding(size_t layer_idx) const {
        return layer_idx < layer_types.size() && layer_types[layer_idx] == "sliding_attention";
    }
    size_t layer_head_dim(size_t layer_idx) const {
        return is_sliding(layer_idx) ? head_dim : global_head_dim;
    }
    size_t layer_kv_heads(size_t layer_idx) const {
        if (is_sliding(layer_idx) || num_global_key_value_heads == 0) {
            return num_key_value_heads;
        }
        return num_global_key_value_heads;
    }
    bool is_kv_shared(size_t layer_idx) const {
        return num_kv_shared_layers > 0 && layer_idx >= first_kv_shared_layer_idx();
    }
    bool layer_k_eq_v(size_t layer_idx) const {
        return attention_k_eq_v && !is_sliding(layer_idx);
    }
    size_t layer_intermediate_size(size_t layer_idx) const {
        return (use_double_wide_mlp && is_kv_shared(layer_idx)) ? (intermediate_size * 2) : intermediate_size;
    }
    // 返回 KV 共享层实际复用的前序同类型层索引（用于 reset_cache 与 forward）
    size_t kv_source_layer(size_t layer_idx) const;
};

// 视觉编码器配置（E2B/E4B 启用 clipped linears；31B/26B-A4B 启用输出 standardize）
struct Gemma4VisionConfig {
    bool enabled{false};
    size_t num_hidden_layers{0};
    size_t hidden_size{0};
    size_t intermediate_size{0};
    size_t num_attention_heads{0};
    size_t num_key_value_heads{0};
    size_t head_dim{64};
    size_t patch_size{16};
    size_t pooling_kernel_size{3};
    size_t default_output_length{280};
    size_t position_embedding_size{10240};
    double rms_norm_eps{1e-6};
    double rope_theta{100.0};
    bool use_clipped_linears{false};
    bool standardize{false};
};

// 音频 Conformer 编码器配置（仅 E2B/E4B 存在，31B/26B-A4B 必须完全旁路）
struct Gemma4AudioConfig {
    bool enabled{false};
    size_t num_hidden_layers{0};
    size_t hidden_size{0};
    size_t num_attention_heads{0};
    size_t output_proj_dims{0};
    size_t conv_kernel_size{5};
    std::vector<size_t> subsampling_conv_channels;
    size_t attention_chunk_size{12};
    size_t attention_context_left{13};
    size_t attention_context_right{0};
    double attention_logit_cap{50.0};
    double residual_weight{0.5};
    double rms_norm_eps{1e-6};
    bool use_clipped_linears{true};
};

struct Gemma4Config {
    int64_t boi_token_id{255999};
    int64_t boa_token_id{256000};
    int64_t image_token_id{258880};
    int64_t audio_token_id{258881};
    int64_t eoi_token_id{258882};
    int64_t eoa_token_id{258883};
    int64_t video_token_id{258884};
    size_t vision_soft_tokens_per_image{280};
    bool tie_word_embeddings{true};

    Gemma4TextConfig text;
    Gemma4VisionConfig vision;
    Gemma4AudioConfig audio;

    static Gemma4Config from_model_config(const std::shared_ptr<infinilm::config::ModelConfig> &model_config);
};

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_text_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

std::shared_ptr<infinilm::config::ModelConfig> create_gemma4_model_config(
    std::shared_ptr<infinilm::config::ModelConfig> model_config);

} // namespace infinilm::models::gemma4
