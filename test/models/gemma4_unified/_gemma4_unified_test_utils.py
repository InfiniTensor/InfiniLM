# -*- coding: utf-8 -*-
"""Shared helpers for the gemma4_unified model-level tests (companion to the
official minimum test set, section 16.3).

Model paths etc. are injected via environment variables (the official
requirements do not ask for uploaded weights):

  GEMMA4_UNIFIED_MODEL_DIR          model directory (config.json +
                                    *.safetensors). When unset or missing the
                                    tests call pytest.skip.
  GEMMA4_UNIFIED_TEST_DEVICE        device type, default "metax" (C550/C500);
                                    CUDA machines may set "cuda".
  GEMMA4_UNIFIED_TEST_DTYPE         weight dtype, default "bfloat16".
  GEMMA4_UNIFIED_TEST_MAX_CACHE_LEN static KV-cache max length, default 4096.

The target model is the official google/gemma-4-12B-it (weights provided by
the evaluation environment). A randomly initialized tiny development model
does not satisfy the text content assertions (the affected tests skip with an
explanation).
"""

import base64
import io
import json
import math
import os
import struct
import wave

import pytest

MODEL_DIR_ENV = "GEMMA4_UNIFIED_MODEL_DIR"
DEVICE_ENV = "GEMMA4_UNIFIED_TEST_DEVICE"
DTYPE_ENV = "GEMMA4_UNIFIED_TEST_DTYPE"
MAX_CACHE_LEN_ENV = "GEMMA4_UNIFIED_TEST_MAX_CACHE_LEN"

DEFAULT_DEVICE = "metax"
DEFAULT_DTYPE = "bfloat16"
DEFAULT_MAX_CACHE_LEN = 4096

# Official 12B text-backbone hidden size (selects the assertion tier for the
# official 12B vs a random tiny development model).
TEXT_HIDDEN_12B = 3840


def model_dir_or_skip() -> str:
    """Model directory (injected via environment variable); skips everything
    when missing (the official requirements do not ask for uploaded
    weights)."""
    path = os.environ.get(MODEL_DIR_ENV, "")
    if not path:
        pytest.skip(
            f"{MODEL_DIR_ENV} is unset (point it at a gemma4_unified "
            f"model directory); skipping by default"
        )
    if not os.path.isdir(path):
        pytest.skip(f"{MODEL_DIR_ENV}={path!r} is not a directory")
    if not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip(f"{path} is missing config.json")
    return path


def read_json(model_dir: str, name: str) -> dict:
    with open(os.path.join(model_dir, name), "r", encoding="utf-8") as f:
        return json.load(f)


def text_config_of(config: dict) -> dict:
    text = config.get("text_config")
    assert isinstance(text, dict), (
        "gemma4_unified config is missing the text_config object"
    )
    return text


def has_checkpoint_weights(model_dir: str) -> bool:
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return True
    return os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json"))


def read_safetensors_header_keys(model_dir: str) -> dict:
    """Parse safetensors headers directly and return
    {key: {"dtype": ..., "shape": [...]}}.

    Does not depend on torch; both single-file and sharded-index layouts are
    supported. Skips when no weight files exist (the official requirements do
    not ask for uploaded weights).
    """
    single = os.path.join(model_dir, "model.safetensors")
    index = os.path.join(model_dir, "model.safetensors.index.json")
    if os.path.isfile(single):
        files = [single]
    elif os.path.isfile(index):
        with open(index, "r", encoding="utf-8") as f:
            mapping = json.load(f)
        files = sorted(
            {os.path.join(model_dir, p) for p in set(mapping["weight_map"].values())}
        )
    else:
        pytest.skip(
            f"no safetensors weights under {model_dir} (the official "
            f"requirements do not ask for uploaded weights); skipping"
        )

    tensors = {}
    for path in files:
        with open(path, "rb") as f:
            header_len = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(header_len))
        header.pop("__metadata__", None)
        for name, info in header.items():
            tensors[name] = {
                "dtype": info["dtype"],
                "shape": [int(v) for v in info["shape"]],
            }
    return tensors


def greedy_params(max_tokens: int, ignore_eos: bool = False):
    """Official greedy setup (temperature=0 hits the engine greedy fast path;
    top_k=1)."""
    from infinilm import SamplingParams

    return SamplingParams(
        temperature=0.0,
        top_p=1.0,
        top_k=1,
        max_tokens=max_tokens,
        ignore_eos=ignore_eos,
    )


def text_messages(text: str):
    return [{"role": "user", "content": [{"type": "text", "text": text}]}]


def make_test_image_bytes() -> bytes:
    """Deterministic synthetic test image (geometric shapes; no external
    assets)."""
    from PIL import Image, ImageDraw

    width, height = 128, 128
    image = Image.new("RGB", (width, height), (240, 240, 240))
    draw = ImageDraw.Draw(image)
    draw.ellipse(
        [width // 4, height // 4, width * 3 // 4, height * 3 // 4],
        fill=(30, 90, 200),
    )
    draw.rectangle([0, 0, width // 8, height // 8], fill=(20, 20, 20))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def image_data_uri(png_bytes: bytes) -> str:
    return "data:image/png;base64," + base64.b64encode(png_bytes).decode()


AUDIO_SAMPLE_RATE = 16000
AUDIO_SAMPLES_PER_TOKEN = 640


def make_test_wav_bytes(
    seconds: float = 1.0,
    sample_rate: int = AUDIO_SAMPLE_RATE,
    frequency: float = 440.0,
    amplitude: float = 0.3,
) -> bytes:
    """Deterministic synthetic test audio (440 Hz sine, 16 kHz mono 16-bit PCM
    WAV)."""
    sample_count = int(round(seconds * sample_rate))
    frames = bytearray()
    for index in range(sample_count):
        value = int(
            round(
                amplitude
                * 32767.0
                * math.sin(2.0 * math.pi * frequency * index / sample_rate)
            )
        )
        frames += struct.pack("<h", value)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(bytes(frames))
    return buffer.getvalue()


def wav_data_uri(wav_bytes: bytes) -> str:
    return "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode()


def audio_token_frames(seconds: float) -> int:
    """Audio placeholder token count (HF: samples_per_token=640, frames =
    ceil(n/640))."""
    samples = int(round(seconds * AUDIO_SAMPLE_RATE))
    return int(math.ceil(samples / AUDIO_SAMPLES_PER_TOKEN))


def count_token(token_ids, token_id: int) -> int:
    return sum(1 for token in token_ids if int(token) == int(token_id))


def assert_runs_on_device(state):
    """Log/device assertions for the no-operator-level-CPU-fallback check
    (official section 16.3).

    1) The engine init log reports "on device <device>" (llm.py: LLMEngine
       initialized ...);
    2) The device object bound by the ModelRunner is exactly the target device
       (not CPU);
    Returns the InferEngine (used by the weight-residency assertions in
    test_checkpoint).
    """
    llm = state.llm
    runner_device = str(llm.engine.model_runner.device)
    assert runner_device.startswith(state.device), (
        f"ModelRunner device = {runner_device!r}, expected {state.device!r}"
    )
    joined = "\n".join(state.log_messages)
    assert f"on device {state.device}" in joined, (
        "the engine init log does not report the target device "
        "(was the critical path not bound to the target device?)"
    )
    return llm.engine.model_runner.model_engine
