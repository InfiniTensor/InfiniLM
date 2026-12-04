# -*- coding: utf-8 -*-
"""gemma4_unified 文本推理测试（官方 §13.2 / §16.3：text-only 必测）。

- 固定 prompt + 贪心解码（temperature=0，官方口径）：输出含预期关键词；
- 首答自然 EOS 结束（France 用例：验证 eos_token_ids 生效）；
- 相同请求重复两次 → token ids 完全一致（贪心确定性；static 前缀缓存开启时的复用路径不改变结果）；
- 无 operator-level CPU fallback：设备/日志断言（§16.3）。

目标模型 = 官方 12B（评测环境提供权重）。随机 tiny 开发模型不满足文本内容断言，
对应内容用例会 skip 并注明（plumbing 仍被其余文件覆盖）。
"""

import pytest

import _gemma4_unified_test_utils as utils

CAPITAL_PROMPT = "What is the capital of France?"
PLANET_PROMPT = "Which planet is known as the Red Planet?"


def _text_hidden(model_dir: str) -> int:
    config = utils.read_json(model_dir, "config.json")
    return int(utils.text_config_of(config).get("hidden_size", 0))


def _skip_unless_official_text_model(model_dir: str) -> None:
    if _text_hidden(model_dir) < 1000:
        pytest.skip("文本内容断言针对官方 12B（hidden≥1000）；随机 tiny 开发模型不适用")


def test_text_capital_of_france(gemma4_engine):
    _skip_unless_official_text_model(gemma4_engine.model_dir)
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    outputs = llm.chat(
        messages=utils.text_messages(CAPITAL_PROMPT),
        sampling_params=utils.greedy_params(max_tokens=64),
        use_tqdm=False,
    )
    assert len(outputs) == 1
    result = outputs[0]
    assert result.outputs, "未产生生成结果"

    text = result.outputs[0].text.lower()
    assert "paris" in text, f"输出未见 Paris：{result.outputs[0].text!r}"
    assert result.finish_reason is not None
    assert result.finish_reason.value in ("eos_token", "stop"), (
        f"期望自然 EOS 结束（eos_token_ids 生效），实际 finish_reason="
        f"{result.finish_reason.value!r}"
    )


def test_text_greedy_deterministic_replay(gemma4_engine):
    """相同请求重复两次，贪心 token ids 必须完全一致（含前缀缓存复用路径）。"""
    _skip_unless_official_text_model(gemma4_engine.model_dir)
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    first = llm.chat(
        messages=utils.text_messages(CAPITAL_PROMPT),
        sampling_params=utils.greedy_params(max_tokens=64),
        use_tqdm=False,
    )[0]
    second = llm.chat(
        messages=utils.text_messages(CAPITAL_PROMPT),
        sampling_params=utils.greedy_params(max_tokens=64),
        use_tqdm=False,
    )[0]

    first_ids = list(first.outputs[0].token_ids)
    second_ids = list(second.outputs[0].token_ids)
    assert first_ids, "首次请求未生成 token"
    assert first_ids == second_ids, (
        f"贪心解码不确定：first={first_ids} second={second_ids}"
    )


def test_text_red_planet(gemma4_engine):
    _skip_unless_official_text_model(gemma4_engine.model_dir)
    utils.assert_runs_on_device(gemma4_engine)

    llm = gemma4_engine.llm
    outputs = llm.chat(
        messages=utils.text_messages(PLANET_PROMPT),
        sampling_params=utils.greedy_params(max_tokens=64),
        use_tqdm=False,
    )
    result = outputs[0]
    text = result.outputs[0].text.lower()
    assert "mars" in text, f"输出未见 Mars：{result.outputs[0].text!r}"
    assert result.finish_reason is not None
    assert result.finish_reason.value != "error"
