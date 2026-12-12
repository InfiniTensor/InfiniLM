# -*- coding: utf-8 -*-
"""gemma4_unified configuration and registration tests (official minimum test
set, section 16.3; 256K config parsing, section 13.2).

Coverage:
1. model_type = gemma4_unified and processor registry wiring;
2. Text backbone structure (official 12B: 48 layers / hidden 3840 / 16Q8KV /
   sliding window 1024 / 8 global + 40 sliding layers / dual-variant p-RoPE /
   K=V / softcap 30);
3. Vision/audio lightweight projection config (official 12B:
   num_soft_tokens=280 / 640 samples per token / eps=1e-6);
4. **256K context config parses**: config.json declares 262144 -> the Python
   config pipeline (infinilm.infer_engine.read_hf_config, the same read path
   as the engine);
5. The engine constructs successfully from that config (session fixture; with
   device assertions per section 16.3).

The model directory is injected via GEMMA4_UNIFIED_MODEL_DIR; engine tests
skip when weights are absent.
"""

import _gemma4_unified_test_utils as utils
import pytest


def test_model_type_and_processor_registry(model_dir):
    config = utils.read_json(model_dir, "config.json")
    assert config.get("model_type") == "gemma4_unified"

    from infinilm.processors.processor import get_processor_class

    processor_cls = get_processor_class("gemma4_unified")
    assert processor_cls.__name__ == "Gemma4UnifiedProcessor"


def test_text_backbone_structure(model_dir):
    config = utils.read_json(model_dir, "config.json")
    text = utils.text_config_of(config)

    layer_types = text.get("layer_types")
    num_layers = int(text["num_hidden_layers"])
    assert isinstance(layer_types, list) and len(layer_types) == num_layers, (
        "layer_types length must equal num_hidden_layers"
    )
    assert set(layer_types) <= {"sliding_attention", "full_attention"}
    assert "sliding_attention" in layer_types and "full_attention" in layer_types, (
        "hybrid attention must contain both sliding and global layers"
    )

    assert int(text["sliding_window"]) > 0
    assert int(text["max_position_embeddings"]) > 0

    rope = text.get("rope_parameters")
    assert isinstance(rope, dict), (
        "gemma4_unified requires dual-variant rope_parameters"
    )
    sliding_rope = rope.get("sliding_attention") or {}
    full_rope = rope.get("full_attention") or {}
    assert sliding_rope.get("rope_type", "default") == "default"
    assert float(sliding_rope.get("rope_theta", 10000.0)) == pytest.approx(10000.0)
    assert full_rope.get("rope_type") == "proportional"
    partial = float(full_rope.get("partial_rotary_factor", 0.0))
    assert 0.0 < partial <= 1.0
    assert float(full_rope.get("rope_theta", 0.0)) == pytest.approx(1000000.0)

    # Exact structural assertions for the official 12B tier (hidden 3840)
    if int(text.get("hidden_size", 0)) == utils.TEXT_HIDDEN_12B:
        assert num_layers == 48
        assert int(text["num_attention_heads"]) == 16
        assert int(text["num_key_value_heads"]) == 8
        assert int(text["head_dim"]) == 256
        assert int(text.get("global_head_dim", 0)) == 512
        n_global = sum(1 for t in layer_types if t == "full_attention")
        assert n_global == 8, (
            f"the official 12B should have 8 global layers, got {n_global}"
        )
        assert int(text.get("num_global_key_value_heads", 1)) == 1
        assert bool(text.get("attention_k_eq_v")) is True
        assert float(text.get("final_logit_softcapping", 0.0)) == pytest.approx(30.0)
        assert bool(text.get("tie_word_embeddings")) is True


def test_vision_and_audio_projection_config(model_dir):
    config = utils.read_json(model_dir, "config.json")

    vision = config.get("vision_config")
    assert isinstance(vision, dict), (
        "gemma4_unified requires vision_config (raw patch projection)"
    )
    assert int(vision["mm_embed_dim"]) > 0
    assert int(vision["num_soft_tokens"]) > 0
    assert int(vision.get("patch_size", 0)) > 0
    assert float(vision["rms_norm_eps"]) > 0.0

    audio = config.get("audio_config")
    assert isinstance(audio, dict), (
        "gemma4_unified requires audio_config (raw waveform projection)"
    )
    assert int(audio["audio_embed_dim"]) > 0
    assert int(audio["audio_samples_per_token"]) > 0
    assert float(audio["rms_norm_eps"]) > 0.0

    if int(vision["mm_embed_dim"]) == utils.TEXT_HIDDEN_12B:
        assert int(vision["num_soft_tokens"]) == 280
        assert int(audio["audio_samples_per_token"]) == 640


def test_256k_context_config_parses(model_dir):
    """Section 13.2: the 256K context config parses (official 12B declares
    262144)."""
    config = utils.read_json(model_dir, "config.json")
    text = utils.text_config_of(config)

    from infinilm.infer_engine import read_hf_config

    pipeline_config = read_hf_config(model_dir)  # the same read path as the engine
    pipeline_text = utils.text_config_of(pipeline_config)
    declared = int(pipeline_text["max_position_embeddings"])
    assert declared == int(text["max_position_embeddings"])

    if int(text.get("hidden_size", 0)) == utils.TEXT_HIDDEN_12B:
        assert declared == 262144, (
            f"the official 12B should declare 256K (262144) context, got {declared}"
        )
    else:
        assert declared >= 32768, (
            f"max_position_embeddings is unexpectedly small: {declared}"
        )


def test_engine_constructs_from_config(gemma4_engine):
    """The engine constructs successfully from config.json (including the
    dual-variant RoPE table construction) plus device assertions (section
    16.3)."""
    engine = utils.assert_runs_on_device(gemma4_engine)
    assert engine.model_type == "gemma4_unified"
    assert type(gemma4_engine.llm.engine.processor).__name__ == "Gemma4UnifiedProcessor"
    config = utils.read_json(gemma4_engine.model_dir, "config.json")
    text = utils.text_config_of(config)
    hf_text = utils.text_config_of(engine.hf_config)
    assert int(hf_text["max_position_embeddings"]) == int(
        text["max_position_embeddings"]
    ), "the engine-read max_position_embeddings disagrees with config.json"
