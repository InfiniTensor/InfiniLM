from unittest.mock import patch

import pytest
from infinilm.processors import get_processor_class


@pytest.fixture
def processor(tmp_path):
    with patch("transformers.AutoTokenizer.from_pretrained") as load:
        load.return_value.chat_template = None
        load.return_value.bos_token = "<bos>"
        load.return_value.eos_token = "<eos>"
        return get_processor_class("deepseek_v4")(str(tmp_path))


@pytest.mark.parametrize("thinking", [True, False])
def test_text_chat(processor, thinking):
    messages = [{"role": "user", "content": "1+1?"}]
    prefix = "<bos><｜User｜>1+1?"
    assert processor.apply_chat_template(messages, tokenize=False) == prefix
    prompt = processor.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking
    )
    assert prompt == prefix + "<｜Assistant｜>" + (
        "<think>" if thinking else "</think>"
    )


def test_reject_tools(processor):
    with pytest.raises(ValueError, match="plain text"):
        processor.apply_chat_template(
            [{"role": "user", "content": "Compute."}], tools=[{"type": "function"}]
        )
