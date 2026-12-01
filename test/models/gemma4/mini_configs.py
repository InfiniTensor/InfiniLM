"""Mini Gemma 4 configurations preserving all architectural switches for Level 1 testing."""

from __future__ import annotations

import copy


def _base_common() -> dict:
    return {
        "architectures": ["Gemma4ForConditionalGeneration"],
        "audio_token_id": 258881,
        "boa_token_id": 256000,
        "boi_token_id": 255999,
        "dtype": "bfloat16",
        "eoa_token_id": 258883,
        "eoa_token_index": 258883,
        "eoi_token_id": 258882,
        "eos_token_id": [1, 106],
        "image_token_id": 258880,
        "initializer_range": 0.02,
        "model_type": "gemma4",
        "tie_word_embeddings": True,
        "video_token_id": 258884,
        "vision_soft_tokens_per_image": 4,
    }


def _mini_vision_config(*, use_clipped_linears: bool, standardize: bool) -> dict:
    return {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "default_output_length": 4,
        "dtype": "bfloat16",
        "global_head_dim": 16,
        "head_dim": 16,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 32,
        "intermediate_size": 64,
        "max_position_embeddings": 1024,
        "model_type": "gemma4_vision",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "num_key_value_heads": 2,
        "patch_size": 4,
        "pooling_kernel_size": 2,
        "position_embedding_size": 64,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {"rope_theta": 100.0, "rope_type": "default"},
        "standardize": standardize,
        "use_clipped_linears": use_clipped_linears,
    }


def _mini_audio_config() -> dict:
    return {
        "attention_chunk_size": 4,
        "attention_context_left": 4,
        "attention_context_right": 0,
        "attention_invalid_logits_value": -1e9,
        "attention_logit_cap": 50.0,
        "conv_kernel_size": 3,
        "dtype": "bfloat16",
        "hidden_act": "silu",
        "hidden_size": 32,
        "model_type": "gemma4_audio",
        "num_attention_heads": 2,
        "num_hidden_layers": 2,
        "output_proj_dims": 64,
        "residual_weight": 0.5,
        "rms_norm_eps": 1e-6,
        "subsampling_conv_channels": [8, 4],
        "use_clipped_linears": True,
    }


def get_mini_configs() -> dict[str, dict]:
    rope_params = {
        "full_attention": {
            "partial_rotary_factor": 0.25,
            "rope_theta": 1000000.0,
            "rope_type": "proportional",
        },
        "sliding_attention": {
            "rope_theta": 10000.0,
            "rope_type": "default",
        },
    }

    # 1. Mini E2B: 4 layers (3 sliding + 1 full), kv_shared=2, double_wide_mlp=True, PLE=16, Vision+Audio
    e2b = _base_common()
    e2b["text_config"] = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_k_eq_v": False,
        "bos_token_id": 2,
        "dtype": "bfloat16",
        "enable_moe_block": False,
        "eos_token_id": 1,
        "final_logit_softcapping": 30.0,
        "global_head_dim": 32,
        "head_dim": 16,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 64,
        "hidden_size_per_layer_input": 16,
        "intermediate_size": 128,
        "layer_types": [
            "sliding_attention",
            "full_attention",
            "sliding_attention",
            "full_attention",
        ],
        "max_position_embeddings": 1024,
        "model_type": "gemma4_text",
        "num_attention_heads": 4,
        "num_global_key_value_heads": None,
        "num_hidden_layers": 4,
        "num_key_value_heads": 1,
        "num_kv_shared_layers": 2,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-6,
        "rope_parameters": copy.deepcopy(rope_params),
        "sliding_window": 16,
        "tie_word_embeddings": True,
        "use_bidirectional_attention": None,
        "use_cache": True,
        "use_double_wide_mlp": True,
        "vocab_size": 256,
        "vocab_size_per_layer_input": 256,
    }
    e2b["vision_config"] = _mini_vision_config(
        use_clipped_linears=True, standardize=False
    )
    e2b["audio_config"] = _mini_audio_config()

    # 2. Mini E4B: 4 layers, kv_shared=2, double_wide_mlp=False, PLE=16, Vision+Audio
    e4b = copy.deepcopy(e2b)
    e4b["text_config"]["num_key_value_heads"] = 2
    e4b["text_config"]["use_double_wide_mlp"] = False

    # 3. Mini 31B: 4 layers, attention_k_eq_v=True, num_global_key_value_heads=2, no PLE, no Audio, standardize=True
    m31b = _base_common()
    m31b["text_config"] = {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attention_k_eq_v": True,
        "bos_token_id": 2,
        "dtype": "bfloat16",
        "enable_moe_block": False,
        "eos_token_id": 1,
        "final_logit_softcapping": 30.0,
        "global_head_dim": 32,
        "head_dim": 16,
        "hidden_activation": "gelu_pytorch_tanh",
        "hidden_size": 64,
        "hidden_size_per_layer_input": 0,
        "intermediate_size": 128,
        "layer_types": [
            "sliding_attention",
            "sliding_attention",
            "sliding_attention",
            "full_attention",
        ],
        "max_position_embeddings": 1024,
        "model_type": "gemma4_text",
        "num_attention_heads": 4,
        "num_global_key_value_heads": 2,
        "num_hidden_layers": 4,
        "num_key_value_heads": 4,
        "num_kv_shared_layers": 0,
        "pad_token_id": 0,
        "rms_norm_eps": 1e-6,
        "rope_parameters": copy.deepcopy(rope_params),
        "sliding_window": 16,
        "tie_word_embeddings": True,
        "use_bidirectional_attention": "vision",
        "use_cache": True,
        "use_double_wide_mlp": False,
        "vocab_size": 256,
        "vocab_size_per_layer_input": 256,
    }
    m31b["vision_config"] = _mini_vision_config(
        use_clipped_linears=False, standardize=True
    )

    # 4. Mini 26B-A4B: MoE (8 experts, top-2), attention_k_eq_v=True, no PLE, no Audio
    moe = copy.deepcopy(m31b)
    moe["text_config"].update(
        {
            "enable_moe_block": True,
            "intermediate_size": 64,
            "moe_intermediate_size": 32,
            "num_experts": 8,
            "top_k_experts": 2,
            "num_global_key_value_heads": 1,
            "num_key_value_heads": 2,
        }
    )

    return {
        "e2b": e2b,
        "e4b": e4b,
        "31b": m31b,
        "26b_a4b": moe,
    }
