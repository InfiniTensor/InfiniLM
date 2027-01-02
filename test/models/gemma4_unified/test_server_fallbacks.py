"""Host unit tests for Gemma 4 Unified chat-template and audio decode fallbacks."""

import ast
import base64
import importlib.util
import shutil
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[3]
PROCESSOR_PATH = REPO / "python/infinilm/processors/gemma4_unified_processor.py"
MULTIMODAL_PATH = REPO / "python/infinilm/multimodal/multimodal.py"


def _load_processor_cls():
    tree = ast.parse(PROCESSOR_PATH.read_text(encoding="utf-8"))
    cls = next(node for node in tree.body if isinstance(node, ast.ClassDef))
    cls.bases = [ast.Name(id="object", ctx=ast.Load())]
    cls.body = [
        node
        for node in cls.body
        if isinstance(node, ast.FunctionDef)
        and node.name in {"apply_chat_template", "_format_gemma4_turns"}
    ]
    namespace = {"override": lambda fn: fn}
    module = ast.Module(body=[cls], type_ignores=[])
    exec(
        compile(ast.fix_missing_locations(module), str(PROCESSOR_PATH), "exec"),
        namespace,
    )
    return namespace[cls.name]


def _load_multimodal_module():
    spec = importlib.util.spec_from_file_location(
        "infinilm_multimodal_test", MULTIMODAL_PATH
    )
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class _FakeTokenizer:
    def __init__(self, chat_template=None):
        self.chat_template = chat_template
        self.bos_token = "<bos>"
        self.image_token = "<|image|>"
        self.audio_token = "<|audio|>"
        self.calls = []

    def apply_chat_template(self, conversation, **kwargs):
        self.calls.append((conversation, kwargs))
        return "FROM_TOKENIZER_TEMPLATE"

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        return [ord(ch) for ch in text[:4]]


def test_apply_chat_template_uses_tokenizer_template_when_present():
    proc = _load_processor_cls()()
    proc.tokenizer = _FakeTokenizer(chat_template="some jinja template")
    out = proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "a.png"}},
                    {"type": "text", "text": "Describe"},
                ],
            }
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert out == "FROM_TOKENIZER_TEMPLATE"
    conv, kwargs = proc.tokenizer.calls[0]
    assert conv[0]["content"][0] == {"type": "image", "url": "a.png"}
    assert kwargs == {"add_generation_prompt": True, "tokenize": False}


def test_apply_chat_template_fallback_formats_text_and_multimodal_turns():
    proc = _load_processor_cls()()
    proc.tokenizer = _FakeTokenizer(chat_template=None)
    rendered = proc.apply_chat_template(
        [
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": "img.png"}},
                    {"type": "audio_url", "audio_url": {"url": "clip.mp3"}},
                    {"type": "text", "text": "What is this?"},
                ],
            },
            {"role": "assistant", "content": "A sample."},
            {"role": "user", "content": "Follow up"},
        ],
        add_generation_prompt=True,
        tokenize=False,
    )
    assert rendered == (
        "<bos>"
        "<|turn>user\n<|image|><|audio|>What is this?<turn|>\n"
        "<|turn>model\nA sample.<turn|>\n"
        "<|turn>user\nFollow up<turn|>\n"
        "<|turn>model\n<|channel>thought\n<channel|>"
    )

    thinking = proc.apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        add_generation_prompt=True,
        enable_thinking=True,
        tokenize=False,
    )
    assert thinking == "<bos><|turn>user\nHello<turn|>\n<|turn>model\n"

    no_prompt = proc.apply_chat_template(
        [{"role": "user", "content": "Hello"}],
        add_generation_prompt=False,
        tokenize=False,
    )
    assert no_prompt == "<bos><|turn>user\nHello<turn|>\n"

    ids = proc.apply_chat_template(
        [{"role": "user", "content": "Hi"}],
        add_generation_prompt=True,
    )
    assert ids == [ord(ch) for ch in "<bos"]


def test_apply_chat_template_fallback_rejects_video():
    proc = _load_processor_cls()()
    proc.tokenizer = _FakeTokenizer(chat_template=None)
    with pytest.raises(NotImplementedError, match="text, image and audio only"):
        proc.apply_chat_template(
            [{"role": "user", "content": [{"type": "video", "url": "v.mp4"}]}],
            tokenize=False,
        )


def test_load_audio_soundfile_stereo_downmix(tmp_path):
    sf = pytest.importorskip("soundfile")
    mm = _load_multimodal_module()
    wav_path = tmp_path / "stereo.wav"
    stereo = np.stack(
        [np.full(160, 0.25, dtype=np.float32), np.full(160, 0.75, dtype=np.float32)],
        axis=-1,
    )
    sf.write(wav_path, stereo, 16000)

    (samples, sr), audio_id = mm._load_audio(str(wav_path))
    assert audio_id == str(wav_path)
    assert sr == 16000
    assert samples.ndim == 1
    assert np.allclose(samples, 0.5, atol=1e-4)

    raw_bytes = wav_path.read_bytes()
    data_url = "data:audio/wav;base64," + base64.b64encode(raw_bytes).decode("ascii")
    (data_samples, data_sr), data_id = mm._load_audio(data_url)
    assert data_id.startswith("data:audio:")
    assert data_sr == 16000
    assert data_samples.ndim == 1
    assert np.allclose(data_samples, 0.5, atol=1e-4)


def test_load_audio_falls_back_to_torchaudio(tmp_path):
    import torch

    mm = _load_multimodal_module()
    fake_path = tmp_path / "clip.mp3"
    fake_path.write_bytes(b"not-a-wav")

    fake_torchaudio = types.SimpleNamespace(
        load=MagicMock(return_value=(torch.tensor([[1.0, 2.0], [3.0, 4.0]]), 22050))
    )

    with (
        patch.dict(sys.modules, {"soundfile": None, "torchaudio": fake_torchaudio}),
    ):
        (samples, sr), audio_id = mm._load_audio(str(fake_path))
    assert audio_id == str(fake_path)
    assert sr == 22050
    assert samples.dtype == np.float32
    assert np.allclose(samples, [2.0, 3.0])


def test_load_audio_falls_back_to_ffmpeg(tmp_path):
    import wave

    mm = _load_multimodal_module()
    if shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg not installed")

    wav_path = tmp_path / "src.wav"
    mp3_path = tmp_path / "sample.mp3"
    t = np.linspace(0.0, 0.25, 4000, endpoint=False, dtype=np.float32)
    pcm16 = np.clip(
        0.25 * np.sin(2 * np.pi * 440.0 * t) * 32767.0, -32768, 32767
    ).astype("<i2")
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm16.tobytes())
    res = subprocess.run(
        ["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav_path), str(mp3_path)],
        capture_output=True,
        check=False,
    )
    if res.returncode != 0:
        pytest.skip("ffmpeg lacks mp3 encoder in this environment")

    with patch.dict(sys.modules, {"soundfile": None, "torchaudio": None}):
        (samples, sr), audio_id = mm._load_audio(str(mp3_path))
        data_url = "data:audio/mp3;base64," + base64.b64encode(
            mp3_path.read_bytes()
        ).decode("ascii")
        (data_samples, data_sr), data_id = mm._load_audio(data_url)

    assert audio_id == str(mp3_path)
    assert sr == 16000
    assert samples.dtype == np.float32
    assert samples.ndim == 1
    assert samples.shape[0] > 0
    assert data_id.startswith("data:audio:")
    assert data_sr == 16000
    assert data_samples.dtype == np.float32
    assert data_samples.shape[0] > 0

    stereo_wav = tmp_path / "stereo_mean.wav"
    stereo = np.stack(
        [np.full(400, 0.2, dtype=np.float32), np.full(400, 0.6, dtype=np.float32)],
        axis=-1,
    )
    pcm_stereo = np.clip(stereo * 32767.0, -32768, 32767).astype("<i2")
    with wave.open(str(stereo_wav), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(16000)
        wf.writeframes(pcm_stereo.tobytes())
    with patch.dict(sys.modules, {"soundfile": None, "torchaudio": None}):
        (mean_samples, mean_sr), _ = mm._load_audio(str(stereo_wav))
    assert mean_sr == 16000
    assert mean_samples.dtype == np.float32
    assert np.allclose(mean_samples, 0.4, atol=1e-4)


def test_load_audio_raises_actionable_error_when_all_decoders_fail(tmp_path):
    mm = _load_multimodal_module()
    bad_path = tmp_path / "broken.mp3"
    bad_path.write_bytes(b"corrupt")

    with (
        patch.dict(sys.modules, {"soundfile": None, "torchaudio": None}),
        patch.object(shutil, "which", return_value=None),
    ):
        with pytest.raises(RuntimeError, match="Install torchaudio or ffmpeg"):
            mm._load_audio(str(bad_path))
