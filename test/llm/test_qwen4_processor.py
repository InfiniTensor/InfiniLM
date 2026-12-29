"""Processor selection and image defaults without downloading a checkpoint."""

import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
from infinilm.processors import AutoInfinilmProcessor
from infinilm.processors.qwen3_5_processor import Qwen35Processor
from infinilm.processors.qwen4_processor import Qwen4Processor
from transformers import AutoProcessor, AutoTokenizer


def _load(path, model_type):
    (path / "config.json").write_text(json.dumps({"model_type": model_type}))
    return AutoInfinilmProcessor.from_pretrained(str(path))


@pytest.mark.parametrize(
    "model_type,expected_class,minimum",
    [
        ("qwen3_5", Qwen35Processor, 3136),
        ("qwen3_5_moe", Qwen35Processor, 3136),
        ("qwen4_moe", Qwen4Processor, 8192),
    ],
)
def test_processor_selection_and_image_defaults(
    tmp_path, model_type, expected_class, minimum
):
    processor = Mock(return_value={})
    processor.image_processor.size = {"shortest_edge": 8192}
    with patch.object(AutoProcessor, "from_pretrained", return_value=processor):
        wrapper = _load(tmp_path, model_type)
    assert type(wrapper) is expected_class
    wrapper("image", images=[object()])
    assert (
        processor.call_args.kwargs["images_kwargs"]["size"]["shortest_edge"] == minimum
    )
    wrapper("image", images=[object()], images_kwargs={"size": {"shortest_edge": 4096}})
    assert processor.call_args.kwargs["images_kwargs"]["size"]["shortest_edge"] == 4096


@pytest.mark.parametrize("minimum", [0, 2000001])
def test_qwen4_rejects_invalid_image_minimum(tmp_path, minimum):
    processor = Mock()
    processor.image_processor.size = {"shortest_edge": minimum}
    with patch.object(AutoProcessor, "from_pretrained", return_value=processor):
        with pytest.raises(ValueError, match="shortest_edge"):
            _load(tmp_path, "qwen4_moe")


def test_qwen4_processor_fallback(tmp_path, monkeypatch):
    tokenizer = Mock(return_value={"input_ids": [1]})
    fallback = Mock(tokenizer=None, image_processor=None)
    vl = Mock()
    vl.from_pretrained.side_effect = [fallback, OSError("text-only checkpoint")]
    monkeypatch.setitem(
        sys.modules,
        "transformers.models.qwen3_vl.processing_qwen3_vl",
        SimpleNamespace(Qwen3VLProcessor=vl),
    )
    with (
        patch.object(AutoProcessor, "from_pretrained", side_effect=ValueError),
        patch.object(AutoTokenizer, "from_pretrained", return_value=tokenizer),
    ):
        wrapper = _load(tmp_path, "qwen4_moe")
        assert wrapper.processor is fallback
        assert fallback.tokenizer is tokenizer
        text_only = _load(tmp_path, "qwen4_moe")
    assert text_only("hello") == {"input_ids": [1]}
    with pytest.raises(RuntimeError, match="Qwen4 multimodal processor"):
        text_only("image", images=[object()])
