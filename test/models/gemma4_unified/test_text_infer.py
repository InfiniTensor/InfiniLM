# -*- coding: utf-8 -*-
"""gemma4_unified text inference tests (official sections 13.2 / 16.3:
text-only is mandatory).

- Fixed prompts + greedy decoding (temperature=0, the official setup): the
  output contains the expected keyword;
- The first answer ends with a natural EOS (the France case verifies
  eos_token_ids take effect);
- The same request repeated twice yields identical token ids (greedy
  determinism; the reuse path with static prefix caching on does not change
  the result);
- No operator-level CPU fallback: device/log assertions (section 16.3).

Target model = the official 12B (weights provided by the evaluation
environment). A random tiny development model does not satisfy the text
content assertions, so those content tests skip with a note (the plumbing is
still covered by the other files).
"""

import _gemma4_unified_test_utils as utils
import pytest

CAPITAL_PROMPT = "What is the capital of France?"
PLANET_PROMPT = "Which planet is known as the Red Planet?"


def _text_hidden(model_dir: str) -> int:
    config = utils.read_json(model_dir, "config.json")
    return int(utils.text_config_of(config).get("hidden_size", 0))


def _skip_unless_official_text_model(model_dir: str) -> None:
    if _text_hidden(model_dir) < 1000:
        pytest.skip(
            "text content assertions target the official 12B "
            "(hidden>=1000); not applicable to random tiny models"
        )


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
    assert result.outputs, "no generation output produced"

    text = result.outputs[0].text.lower()
    assert "paris" in text, f"Paris not found in the output: {result.outputs[0].text!r}"
    assert result.finish_reason is not None
    assert result.finish_reason.value in ("eos_token", "stop"), (
        f"expected a natural EOS finish (eos_token_ids effective), got finish_reason="
        f"{result.finish_reason.value!r}"
    )


def test_text_greedy_deterministic_replay(gemma4_engine):
    """Repeating the same request twice must yield identical greedy token ids
    (including the prefix-cache reuse path)."""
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
    assert first_ids, "the first request generated no tokens"
    assert first_ids == second_ids, (
        f"greedy decoding is nondeterministic: first={first_ids} second={second_ids}"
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
    assert "mars" in text, f"Mars not found in the output: {result.outputs[0].text!r}"
    assert result.finish_reason is not None
    assert result.finish_reason.value != "error"
