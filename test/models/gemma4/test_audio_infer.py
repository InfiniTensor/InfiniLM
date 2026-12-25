import importlib.util
import json
import os
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import load_raw_config, resolve_model_dir  # noqa: E402
from test_config import small_config  # noqa: E402


@pytest.fixture
def processor_class(monkeypatch):
    # Load the real processor with only its tokenizer and scheduler dependencies
    # stubbed so the preprocessing contract also runs without the native SDK.
    root = Path(__file__).resolve().parents[3] / "python" / "infinilm"
    package = "gemma4_audio_test"
    base = ModuleType(f"{package}.processors.basic_llm_processor")
    base.BasicLLMProcessor = type(
        "BasicLLMProcessor", (), {"__init__": lambda self, path: None}
    )
    scheduler = ModuleType(f"{package}.llm.static_scheduler")
    scheduler.StaticSchedulerOutput = type("StaticSchedulerOutput", (), {})
    monkeypatch.setitem(sys.modules, base.__name__, base)
    monkeypatch.setitem(sys.modules, scheduler.__name__, scheduler)
    spec = importlib.util.spec_from_file_location(
        f"{package}.processors.gemma4_processor",
        root / "processors" / "gemma4_processor.py",
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Gemma4Processor


@pytest.mark.parametrize("variant", ("E2B", "E4B"))
def test_gemma4_audio_infer_alignment(variant, check_gemma4_generation):
    model_dir = resolve_model_dir(variant)
    if model_dir is not None:
        cfg = load_raw_config(model_dir)
        assert cfg.get("audio_config") is not None
        assert isinstance(cfg["audio_token_id"], int)
    check_gemma4_generation(
        variant,
        "audio",
        (
            (
                "single-audio",
                "Transcribe the speech in this audio clip.",
                ("GEMMA4_AUDIO_PATH",),
            ),
        ),
    )


@pytest.mark.parametrize("variant", ("E2B", "E4B"))
def test_gemma4_variable_length_audio_alignment(variant, check_gemma4_generation):
    check_gemma4_generation(
        variant,
        "audio",
        (
            (
                "two-different-length-audios",
                "Transcribe the two audio clips in order.",
                ("GEMMA4_AUDIO_PATH", "GEMMA4_SECOND_AUDIO_PATH"),
            ),
        ),
    )


@pytest.mark.parametrize(
    "item",
    [
        {"type": "audio", "path": "missing.wav"},
        {"type": "audio_url", "audio_url": {"url": "missing.wav"}},
    ],
)
def test_gemma4_processor_rejects_audio_without_audio_config(
    tmp_path, processor_class, item
):
    (tmp_path / "config.json").write_text('{"audio_config": null}', encoding="utf-8")
    processor = processor_class(str(tmp_path))
    with pytest.raises(ValueError, match="audio_config"):
        processor.apply_chat_template([{"role": "user", "content": [item]}])


def test_gemma4_processor_packs_variable_length_audio(tmp_path, processor_class):
    (tmp_path / "config.json").write_text('{"audio_token_id": 42}', encoding="utf-8")
    processor = processor_class(str(tmp_path))
    tokens = np.array([[1, 42, 42, 2, 42, 42, 42, 3]])
    clips = np.arange(2 * 12 * 128, dtype=np.float32).reshape(2, 12, 128)
    masks = np.arange(12) < np.array([5, 10])[:, None]
    packed = processor._pack_media(
        {"input_ids": tokens, "input_features": clips, "input_features_mask": masks},
        image_count=0,
        audio_count=2,
    )
    np.testing.assert_array_equal(packed["input_ids"], tokens)
    assert packed["audio_bound"] == [(1, 3), (4, 7)]
    assert packed["requires_full_prefill"] is True
    for index, frames in enumerate((5, 10)):
        np.testing.assert_array_equal(
            packed["audio_features"][index], clips[index, :frames]
        )


def test_gemma4_31b_has_no_audio_modality():
    model_dir = resolve_model_dir("31b")
    if model_dir is None:
        pytest.skip("Set GEMMA4_31B_PATH to verify 31B audio absence")

    cfg = load_raw_config(model_dir)
    assert cfg.get("audio_config") is None


def test_gemma4_native_forward_rejects_audio_without_audio_config(tmp_path):
    infini = pytest.importorskip("infinilm._core", exc_type=ImportError)
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine

    device = os.getenv("GEMMA4_DEVICE")
    if not device:
        pytest.skip("Set GEMMA4_DEVICE to run the native Gemma 4 audio rejection test")
    config = small_config()
    config.update(audio_config=None, dtype="bfloat16")
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    engine = InferEngine(
        tmp_path,
        device=infini.device(device),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=8),
    )
    with pytest.raises(ValueError, match="audio_config"):
        engine.forward_raw(
            infini.from_list([[1, 2]], dtype=infini.int64),
            position_ids=infini.from_list([[0, 1]], dtype=infini.int64),
            past_kv_lengths=infini.from_list([0], dtype=infini.int32),
            total_kv_lengths=infini.from_list([2], dtype=infini.int32),
            input_offsets=infini.from_list([0, 2], dtype=infini.int32),
            cu_seqlens=infini.from_list([0, 2], dtype=infini.int32),
            audio_features=[infini.from_list([[0.0] * 128], dtype=infini.float32)],
            audio_positions=[(0, 1, 2)],
        )
