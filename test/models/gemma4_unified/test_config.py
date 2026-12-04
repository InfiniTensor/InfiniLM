# -*- coding: utf-8 -*-
"""gemma4_unified 配置与注册测试（官方最低测试集 §16.3；256K 配置解析 §13.2）。

覆盖：
1. model_type = gemma4_unified 与 processor 注册表接入；
2. 文本骨干结构（官方 12B：48 层 / hidden 3840 / 16Q8KV / 滑窗 1024 /
   8 全局 + 40 滑窗 / 双制式 p-RoPE / K=V / softcap 30）；
3. 视觉/音频轻量投影配置（官方 12B：num_soft_tokens=280 / 640 采样每 token / eps=1e-6）；
4. **256K context 配置可解析**：config.json 声明 262144 → Python 配置管线
   （infinilm.infer_engine.read_hf_config，与引擎同一读取路径）；
5. 引擎按该配置成功构造（会话级夹具；含设备断言 §16.3）。

模型目录经 GEMMA4_UNIFIED_MODEL_DIR 注入；权重缺失时引擎用例 skip。
"""

import pytest

import _gemma4_unified_test_utils as utils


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
        "layer_types 长度必须等于 num_hidden_layers"
    )
    assert set(layer_types) <= {"sliding_attention", "full_attention"}
    assert "sliding_attention" in layer_types and "full_attention" in layer_types, (
        "hybrid attention 必须同时包含滑窗层与全局层"
    )

    assert int(text["sliding_window"]) > 0
    assert int(text["max_position_embeddings"]) > 0

    rope = text.get("rope_parameters")
    assert isinstance(rope, dict), "gemma4_unified 需要双制式 rope_parameters"
    sliding_rope = rope.get("sliding_attention") or {}
    full_rope = rope.get("full_attention") or {}
    assert sliding_rope.get("rope_type", "default") == "default"
    assert float(sliding_rope.get("rope_theta", 10000.0)) == pytest.approx(10000.0)
    assert full_rope.get("rope_type") == "proportional"
    partial = float(full_rope.get("partial_rotary_factor", 0.0))
    assert 0.0 < partial <= 1.0
    assert float(full_rope.get("rope_theta", 0.0)) == pytest.approx(1000000.0)

    # 官方 12B 档位（hidden 3840）的精确结构断言
    if int(text.get("hidden_size", 0)) == utils.TEXT_HIDDEN_12B:
        assert num_layers == 48
        assert int(text["num_attention_heads"]) == 16
        assert int(text["num_key_value_heads"]) == 8
        assert int(text["head_dim"]) == 256
        assert int(text.get("global_head_dim", 0)) == 512
        n_global = sum(1 for t in layer_types if t == "full_attention")
        assert n_global == 8, f"官方 12B 应有 8 个全局层，实际 {n_global}"
        assert int(text.get("num_global_key_value_heads", 1)) == 1
        assert bool(text.get("attention_k_eq_v")) is True
        assert float(text.get("final_logit_softcapping", 0.0)) == pytest.approx(30.0)
        assert bool(text.get("tie_word_embeddings")) is True


def test_vision_and_audio_projection_config(model_dir):
    config = utils.read_json(model_dir, "config.json")

    vision = config.get("vision_config")
    assert isinstance(vision, dict), (
        "gemma4_unified 需要 vision_config（raw patch 投影）"
    )
    assert int(vision["mm_embed_dim"]) > 0
    assert int(vision["num_soft_tokens"]) > 0
    assert int(vision.get("patch_size", 0)) > 0
    assert float(vision["rms_norm_eps"]) > 0.0

    audio = config.get("audio_config")
    assert isinstance(audio, dict), "gemma4_unified 需要 audio_config（raw 波形投影）"
    assert int(audio["audio_embed_dim"]) > 0
    assert int(audio["audio_samples_per_token"]) > 0
    assert float(audio["rms_norm_eps"]) > 0.0

    if int(vision["mm_embed_dim"]) == utils.TEXT_HIDDEN_12B:
        assert int(vision["num_soft_tokens"]) == 280
        assert int(audio["audio_samples_per_token"]) == 640


def test_256k_context_config_parses(model_dir):
    """§13.2：256K context 配置可解析（官方 12B 声明 262144）。"""
    config = utils.read_json(model_dir, "config.json")
    text = utils.text_config_of(config)

    from infinilm.infer_engine import read_hf_config

    pipeline_config = read_hf_config(model_dir)  # 引擎同款读取路径
    pipeline_text = utils.text_config_of(pipeline_config)
    declared = int(pipeline_text["max_position_embeddings"])
    assert declared == int(text["max_position_embeddings"])

    if int(text.get("hidden_size", 0)) == utils.TEXT_HIDDEN_12B:
        assert declared == 262144, (
            f"官方 12B 应声明 256K（262144）上下文，实际 {declared}"
        )
    else:
        assert declared >= 32768, f"max_position_embeddings 异常偏小：{declared}"


def test_engine_constructs_from_config(gemma4_engine):
    """引擎按 config.json 成功构造（含双制式 RoPE 表构建）+ 设备断言（§16.3）。"""
    engine = utils.assert_runs_on_device(gemma4_engine)
    assert engine.model_type == "gemma4_unified"
    assert type(gemma4_engine.llm.engine.processor).__name__ == "Gemma4UnifiedProcessor"
    config = utils.read_json(gemma4_engine.model_dir, "config.json")
    text = utils.text_config_of(config)
    hf_text = utils.text_config_of(engine.hf_config)
    assert int(hf_text["max_position_embeddings"]) == int(
        text["max_position_embeddings"]
    ), "引擎读取的 max_position_embeddings 与 config.json 不一致"
