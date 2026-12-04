# -*- coding: utf-8 -*-
"""gemma4_unified 模型级测试的共享工具（官方最低测试集 §16.3 五件套配套）。

模型路径等经环境变量注入（官方不要求上传模型权重）：

  GEMMA4_UNIFIED_MODEL_DIR          模型目录（config.json + *.safetensors）。
                                    未设置/不存在时测试 pytest.skip。
  GEMMA4_UNIFIED_TEST_DEVICE        设备类型，默认 "metax"（C550/C500）；
                                    CUDA 机器可设 "cuda"。
  GEMMA4_UNIFIED_TEST_DTYPE         权重 dtype，默认 "bfloat16"。
  GEMMA4_UNIFIED_TEST_MAX_CACHE_LEN static KV cache 最大长度，默认 4096。

测试目标模型 = 官方 google/gemma-4-12B-it（权重由评测环境提供）。
随机初始化的 tiny 开发模型不满足文本内容断言（对应用例内部 skip 并说明）。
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

# 官方 12B 文本骨干 hidden（用于区分"官方 12B"与"随机 tiny 开发模型"的断言档位）
TEXT_HIDDEN_12B = 3840


def model_dir_or_skip() -> str:
    """模型目录（环境变量注入）；缺失时 skip 全部测试（官方不要求上传权重）。"""
    path = os.environ.get(MODEL_DIR_ENV, "")
    if not path:
        pytest.skip(f"未设置 {MODEL_DIR_ENV}（指向 gemma4_unified 模型目录）；缺省跳过")
    if not os.path.isdir(path):
        pytest.skip(f"{MODEL_DIR_ENV}={path!r} 不是目录")
    if not os.path.isfile(os.path.join(path, "config.json")):
        pytest.skip(f"{path} 缺少 config.json")
    return path


def read_json(model_dir: str, name: str) -> dict:
    with open(os.path.join(model_dir, name), "r", encoding="utf-8") as f:
        return json.load(f)


def text_config_of(config: dict) -> dict:
    text = config.get("text_config")
    assert isinstance(text, dict), "gemma4_unified config 缺少 text_config 对象"
    return text


def has_checkpoint_weights(model_dir: str) -> bool:
    if os.path.isfile(os.path.join(model_dir, "model.safetensors")):
        return True
    return os.path.isfile(os.path.join(model_dir, "model.safetensors.index.json"))


def read_safetensors_header_keys(model_dir: str) -> dict:
    """直接解析 safetensors 文件头，返回 {key: {"dtype":..., "shape": [...]}}。

    不依赖 torch；单文件与分片 index 两种布局均支持。
    无权重文件时 skip（官方不要求上传权重）。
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
        pytest.skip(f"{model_dir} 下没有 safetensors 权重（官方不要求上传权重）；跳过")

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
    """官方贪心口径（temperature=0 命中引擎 greedy 快路径；top_k=1）。"""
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
    """确定性合成测试图（几何图形；不依赖外部素材文件）。"""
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
    """确定性合成测试音频（440 Hz 正弦，16 kHz 单声道 16-bit PCM WAV）。"""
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
    """音频占位 token 数（HF：samples_per_token=640，帧数=ceil(n/640)）。"""
    samples = int(round(seconds * AUDIO_SAMPLE_RATE))
    return int(math.ceil(samples / AUDIO_SAMPLES_PER_TOKEN))


def count_token(token_ids, token_id: int) -> int:
    return sum(1 for token in token_ids if int(token) == int(token_id))


def assert_runs_on_device(state):
    """无 operator-level CPU fallback 的日志/设备断言（官方 §16.3）。

    1) 引擎初始化日志报告 "on device <device>"（llm.py: LLMEngine initialized ...）；
    2) ModelRunner 绑定到的设备对象确为目标设备（非 CPU）；
    返回 InferEngine（供 test_checkpoint 的权重驻留断言使用）。
    """
    llm = state.llm
    runner_device = str(llm.engine.model_runner.device)
    assert runner_device.startswith(state.device), (
        f"ModelRunner 设备 = {runner_device!r}，期望 {state.device!r}"
    )
    joined = "\n".join(state.log_messages)
    assert f"on device {state.device}" in joined, (
        "引擎初始化日志未报告目标设备（关键路径未绑定到目标设备？）"
    )
    return llm.engine.model_runner.model_engine
