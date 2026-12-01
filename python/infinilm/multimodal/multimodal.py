import base64
import binascii
import hashlib
from io import BytesIO
from typing import List, Union

from PIL import Image


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith("data:image/"):
        try:
            _, encoded = image_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data image URL.") from exc

        try:
            image_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 image data.") from exc

        image_id = f"data:image:{hashlib.sha256(image_data).hexdigest()}"
        return Image.open(BytesIO(image_data)).convert("RGB"), image_id

    return Image.open(image_url).convert("RGB"), image_url


def _load_wav_bytes(audio_data: bytes):
    """纯标准库 WAV 字节流解码，避免无 soundfile/sox 后端时 BytesIO 加载失败。"""
    import wave

    import numpy as np
    import torch

    with wave.open(BytesIO(audio_data), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        frames = wf.readframes(wf.getnframes())
    dtype = {1: np.uint8, 2: np.int16, 4: np.int32}.get(sw)
    if dtype is None:
        raise ValueError(f"Unsupported WAV sample width: {sw}")
    arr = np.frombuffer(frames, dtype=dtype).astype(np.float32)
    if sw == 1:
        arr = (arr - 128.0) / 128.0
    else:
        arr = arr / float(1 << (8 * sw - 1))
    arr = arr.reshape(-1, ch).T
    return torch.from_numpy(arr.copy()), sr


def _load_audio(audio_url):
    """加载本地路径、预解码元组或 data:audio base64 音频输入。"""
    import torchaudio

    if isinstance(audio_url, str) and audio_url.startswith("data:audio/"):
        try:
            header, encoded = audio_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc

        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc

        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        if audio_data[:4] == b"RIFF":
            return _load_wav_bytes(audio_data), audio_id
        fmt = header.split(";", 1)[0].split("/", 1)[-1] or None
        waveform, sample_rate = torchaudio.load(BytesIO(audio_data), format=fmt)
        return (waveform, sample_rate), audio_id

    if isinstance(audio_url, tuple) and len(audio_url) == 2:
        return audio_url, f"preloaded_audio:{id(audio_url)}"

    waveform, sample_rate = torchaudio.load(audio_url)
    return (waveform, sample_rate), audio_url


def has_multimodal_inputs(messages: Union[List[dict], dict]) -> bool:
    """Check if the input messages contain any multimodal inputs."""
    if isinstance(messages, dict):
        messages = [messages]

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            return False

        for item in content:
            if item.get("type") in ["image_url", "video_url", "audio_url"]:
                return True

    return False


def resolve_multimodal_inputs(messages: Union[List[dict], dict]):
    """Get images, videos, audios from the messages."""
    if isinstance(messages, dict):
        messages = [messages]

    images = []
    image_urls = []
    videos = []
    video_urls = []
    audios = []
    audio_urls = []

    for msg in messages:
        content = msg.get("content", [])
        if not isinstance(content, list):
            continue

        for item in content:
            if item.get("type") == "text":
                pass
            elif item.get("type") == "image_url":
                image, image_id = _load_image(item["image_url"]["url"])
                images.append(image)
                image_urls.append(image_id)
            elif item.get("type") == "video_url":
                video = item["video_url"]["url"]
                videos.append(video)
                if isinstance(video, str):
                    video_urls.append(video)
                else:
                    video_urls.append(
                        f"predecoded_video:{len(video_urls)}:{len(video)}"
                    )
            elif item.get("type") == "audio_url":
                audio, audio_id = _load_audio(item["audio_url"]["url"])
                audios.append(audio)
                audio_urls.append(audio_id)
            else:
                raise NotImplementedError(
                    f"Unsupported multimodal input type: {item.get('type')}"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
