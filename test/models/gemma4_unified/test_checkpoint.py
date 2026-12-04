# -*- coding: utf-8 -*-
"""gemma4_unified checkpoint 加载与 remap 测试（官方 §13.1 / §16.3）。

- 从 safetensors 文件头读取 checkpoint 原始键名/形状（不依赖 torch）；
- 会话级引擎已完成 strict 权重加载：框架在装载时强制 missing=0 / unexpected=0，
  任一不满足会在此文件报错（夹具失败）；
- 断言模型键集合 == checkpoint 键集合 ∪ {lm_head.weight}（tied，checkpoint 无此张量），
  形状逐一一致；
- 断言全部权重张量驻留在目标设备（设备断言 —— 无 operator-level CPU fallback，§16.3）。
"""

import _gemma4_unified_test_utils as utils


def test_checkpoint_keys_and_shapes(gemma4_engine):
    model_dir = gemma4_engine.model_dir
    checkpoint = utils.read_safetensors_header_keys(model_dir)
    assert checkpoint, "checkpoint 张量清单为空"

    engine = utils.assert_runs_on_device(gemma4_engine)
    keys = engine.state_dict_keyname()

    # tied lm_head 不在 checkpoint 文件中，由 python 加载器按 tie 规则填充（§13.1）
    expected_keys = set(checkpoint) | {"lm_head.weight"}
    actual_keys = set(keys)
    missing = sorted(expected_keys - actual_keys)
    unexpected = sorted(actual_keys - expected_keys)
    assert not missing, f"模型缺少 checkpoint 的键（前 10）：{missing[:10]}"
    assert not unexpected, f"模型存在清单外的键（前 10）：{unexpected[:10]}"

    state_dict = engine.state_dict()[0]
    assert set(state_dict) == expected_keys

    # 形状逐一对照（TP=1 全量精确）
    config = utils.read_json(model_dir, "config.json")
    text = utils.text_config_of(config)
    lm_head_shape = [int(text["vocab_size"]), int(text["hidden_size"])]

    from infinilm import _core as infinicore

    mismatched = []
    for name, weight in state_dict.items():
        actual_shape = [int(dim) for dim in infinicore.Tensor(weight).shape]
        expected_shape = (
            checkpoint[name]["shape"] if name in checkpoint else lm_head_shape
        )
        if actual_shape != expected_shape:
            mismatched.append((name, actual_shape, expected_shape))
    assert not mismatched, f"形状不一致 {len(mismatched)} 处（前 5）：{mismatched[:5]}"


def test_tied_word_embeddings(gemma4_engine):
    config = utils.read_json(gemma4_engine.model_dir, "config.json")
    text = utils.text_config_of(config)
    assert bool(text.get("tie_word_embeddings")) is True, (
        "官方 gemma4_unified 必须是 tied word embeddings"
    )

    checkpoint = utils.read_safetensors_header_keys(gemma4_engine.model_dir)
    assert "lm_head.weight" not in checkpoint, (
        "checkpoint 不应包含 lm_head.weight（由 tie 填充）"
    )
    assert "model.language_model.embed_tokens.weight" in checkpoint

    keys = set(gemma4_engine.llm.engine.model_runner.model_engine.state_dict_keyname())
    assert "lm_head.weight" in keys
    assert "model.language_model.embed_tokens.weight" in keys


def test_all_weights_on_device(gemma4_engine):
    """设备断言：全部权重驻留目标设备（无 CPU 驻留/无 CPU fallback 证据，§16.3）。"""
    engine = utils.assert_runs_on_device(gemma4_engine)
    state_dict = engine.state_dict()[0]

    from infinilm import _core as infinicore

    devices = {infinicore.Tensor(weight).device.type for weight in state_dict.values()}
    assert devices == {gemma4_engine.device}, (
        f"存在不在目标设备上的权重张量：devices={sorted(devices)}，"
        f"期望 {{{gemma4_engine.device!r}}}"
    )
