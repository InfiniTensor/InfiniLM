from unittest.mock import patch

import pytest
from infinilm.processors import get_processor_class
from tokenizers import Tokenizer, models
from transformers import PreTrainedTokenizerFast


def _processor(template=None):
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")),
        bos_token="<bos>",
        eos_token="<eos>",
        chat_template=template,
    )
    with patch("transformers.AutoTokenizer.from_pretrained", return_value=tokenizer):
        return get_processor_class("deepseek_v4")("unused")


@pytest.mark.parametrize("thinking", [True, False])
def test_text_chat(thinking):
    messages = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Hi"},
        {"role": "assistant", "content": "Hello"},
        {"role": "user", "content": "1+1?"},
    ]
    processor = _processor()
    prompt = processor.apply_chat_template(
        messages, add_generation_prompt=True, tokenize=False, enable_thinking=thinking
    )
    assert prompt == (
        "<bos>Be brief.<｜User｜>Hi<｜Assistant｜></think>Hello<eos>"
        "<｜User｜>1+1?<｜Assistant｜>" + ("<think>" if thinking else "</think>")
    )


def test_prefer_checkpoint_template():
    assert _processor("native").tokenizer.chat_template == "native"
