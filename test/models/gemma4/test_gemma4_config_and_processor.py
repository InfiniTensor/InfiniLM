import base64
import io
import json
import shutil
import subprocess
import tempfile
import unittest
import wave
from pathlib import Path
from unittest import mock

import numpy as np
from infinilm.processors import gemma4_processor


def _make_wav_bytes(
    sample_rate: int = 24000,
    channels: int = 1,
    duration_sec: float = 0.25,
    freq_hz: float = 440.0,
) -> bytes:
    num_frames = int(sample_rate * duration_sec)
    t = np.arange(num_frames, dtype=np.float32) / float(sample_rate)
    mono = 0.5 * np.sin(2.0 * np.pi * freq_hz * t)
    if channels > 1:
        samples = np.stack([mono for _ in range(channels)], axis=1)
    else:
        samples = mono
    pcm = np.clip(samples * 32767.0, -32768, 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


class _FakeTokenizer:
    def convert_tokens_to_ids(self, token: str) -> int:
        return {"<|image|>": 258880, "<|audio|>": 258881}.get(token, -1)


class _FakeHFProcessor:
    def __init__(self):
        self.tokenizer = _FakeTokenizer()
        self.last_conversation = None

    def apply_chat_template(
        self, conversation, tokenize=False, add_generation_prompt=False, **kwargs
    ):
        self.last_conversation = conversation
        return json.dumps(conversation)


class TestGemma4Processor(unittest.TestCase):
    def _build_processor(self, tmpdir: Path):
        cfg = {
            "model_type": "gemma4",
            "dtype": "bfloat16",
            "image_token_id": 258880,
            "audio_token_id": 258881,
            "vision_config": {"pooling_kernel_size": 3},
        }
        (tmpdir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
        fake_hf = _FakeHFProcessor()
        with mock.patch(
            "transformers.AutoProcessor.from_pretrained", return_value=fake_hf
        ):
            proc = gemma4_processor.Gemma4Processor(str(tmpdir))
        return proc, fake_hf

    def test_decode_wav_mono_and_stereo_resamples_to_16k(self):
        wav_24k = _make_wav_bytes(sample_rate=24000, channels=1, duration_sec=0.5)
        out_mono = gemma4_processor._load_audio(wav_24k)
        self.assertEqual(out_mono.dtype, np.float32)
        self.assertEqual(out_mono.ndim, 1)
        self.assertAlmostEqual(len(out_mono), 8000, delta=8)

        wav_44k_stereo = _make_wav_bytes(
            sample_rate=44100, channels=2, duration_sec=0.5
        )
        out_stereo = gemma4_processor._load_audio(wav_44k_stereo)
        self.assertEqual(out_stereo.dtype, np.float32)
        self.assertEqual(out_stereo.ndim, 1)
        self.assertAlmostEqual(len(out_stereo), 8000, delta=16)

    def test_load_audio_data_url_and_file_uri(self):
        wav_16k = _make_wav_bytes(sample_rate=16000, channels=1, duration_sec=0.2)
        encoded = base64.b64encode(wav_16k).decode("ascii")
        out_data = gemma4_processor._load_audio(f"data:audio/wav;base64,{encoded}")
        self.assertEqual(out_data.dtype, np.float32)
        self.assertEqual(len(out_data), 3200)

        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "sample.wav"
            wav_path.write_bytes(wav_16k)
            out_path = gemma4_processor._load_audio(str(wav_path))
            out_uri = gemma4_processor._load_audio(f"file://{wav_path}")
            np.testing.assert_allclose(out_path, out_data, atol=1e-6)
            np.testing.assert_allclose(out_uri, out_data, atol=1e-6)

    def test_load_audio_mp3_via_ffmpeg(self):
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            self.skipTest("ffmpeg is not installed")
        wav_44k = _make_wav_bytes(sample_rate=44100, channels=2, duration_sec=0.5)
        with tempfile.TemporaryDirectory() as td:
            wav_path = Path(td) / "in.wav"
            mp3_path = Path(td) / "in.mp3"
            wav_path.write_bytes(wav_44k)
            proc = subprocess.run(
                [
                    ffmpeg_bin,
                    "-nostdin",
                    "-y",
                    "-hide_banner",
                    "-loglevel",
                    "error",
                    "-i",
                    str(wav_path),
                    "-b:a",
                    "128k",
                    str(mp3_path),
                ],
                check=False,
            )
            if proc.returncode != 0:
                self.skipTest("ffmpeg MP3 encoder unavailable in test environment")
            out_from_path = gemma4_processor._load_audio(str(mp3_path))
            out_from_bytes = gemma4_processor._load_audio(mp3_path.read_bytes())
            self.assertEqual(out_from_path.dtype, np.float32)
            self.assertGreater(len(out_from_path), 7000)
            self.assertLess(len(out_from_path), 9500)
            np.testing.assert_allclose(out_from_path, out_from_bytes, atol=1e-5)

    def test_iter_spans_and_multi_image_audio_mapping(self):
        with tempfile.TemporaryDirectory() as td:
            proc, _ = self._build_processor(Path(td))
            img = proc.image_token_id
            aud = proc.audio_token_id
            tokens = [1, 2, img, img, img, 3, aud, aud, 4, img, img, 5]
            entries = proc.get_mm_token_index_list(
                tokens,
                image_ids=["img_a.png", "img_b.jpg"],
                audio_ids=["clip.mp3"],
            )
            self.assertEqual(
                entries,
                [
                    {"start_index": 2, "end_index": 4, "identifier": "img_a.png"},
                    {"start_index": 6, "end_index": 7, "identifier": "clip.mp3"},
                    {"start_index": 9, "end_index": 10, "identifier": "img_b.jpg"},
                ],
            )

    def test_apply_chat_template_normalizes_openai_media_items(self):
        with tempfile.TemporaryDirectory() as td:
            proc, fake_hf = self._build_processor(Path(td))
            conversation = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Compare these."},
                        {"type": "image_url", "image_url": {"url": "/a.png"}},
                        {"type": "image_url", "image_url": {"url": "/b.png"}},
                        {"type": "audio_url", "audio_url": {"url": "/c.mp3"}},
                    ],
                }
            ]
            proc.apply_chat_template(conversation, add_generation_prompt=True)
            self.assertEqual(
                fake_hf.last_conversation,
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "Compare these."},
                            {"type": "image"},
                            {"type": "image"},
                            {"type": "audio"},
                        ],
                    }
                ],
            )


if __name__ == "__main__":
    unittest.main()
