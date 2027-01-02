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


def _read_pcm_f32_wav(wav_path):
    """Read a mono IEEE-float32 WAV file using stdlib only (no soundfile required)."""
    import struct

    import numpy as np

    with open(wav_path, "rb") as file:
        data = file.read()
    if len(data) < 12 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        raise ValueError("Invalid RIFF/WAVE output from ffmpeg.")
    offset = 12
    audio_format = None
    channels = None
    sampling_rate = None
    bits_per_sample = None
    pcm_bytes = None
    while offset + 8 <= len(data):
        chunk_id = data[offset : offset + 4]
        chunk_size = struct.unpack_from("<I", data, offset + 4)[0]
        offset += 8
        chunk_end = offset + chunk_size
        if chunk_end > len(data):
            raise ValueError("Truncated WAV chunk from ffmpeg.")
        if chunk_id == b"fmt " and chunk_size >= 16:
            audio_format, channels, sampling_rate, _, _, bits_per_sample = (
                struct.unpack_from("<HHIIHH", data, offset)
            )
        elif chunk_id == b"data":
            pcm_bytes = data[offset:chunk_end]
        offset = chunk_end + (chunk_size & 1)
    if (
        audio_format not in (3, 0xFFFE)
        or bits_per_sample != 32
        or sampling_rate is None
        or channels is None
        or channels < 1
        or pcm_bytes is None
    ):
        raise ValueError(
            f"Unsupported ffmpeg WAV format: fmt={audio_format}, "
            f"bits={bits_per_sample}, ch={channels}, sr={sampling_rate}"
        )
    samples = np.frombuffer(pcm_bytes, dtype="<f4").copy()
    if channels > 1:
        usable = (samples.size // channels) * channels
        samples = samples[:usable].reshape(-1, channels).mean(axis=-1)
    return samples, int(sampling_rate)


def _decode_audio(audio_source, *, audio_bytes=None):
    import os
    import shutil
    import subprocess
    import tempfile

    import numpy as np

    sf_error = None
    try:
        import soundfile as sf

        target = BytesIO(audio_bytes) if audio_bytes is not None else audio_source
        samples, sampling_rate = sf.read(target, always_2d=False)
        if isinstance(samples, np.ndarray) and samples.ndim > 1:
            samples = samples.mean(axis=-1)
        return samples, sampling_rate
    except Exception as exc:
        sf_error = exc

    torchaudio_error = None
    try:
        import torchaudio

        target = BytesIO(audio_bytes) if audio_bytes is not None else audio_source
        waveform, sampling_rate = torchaudio.load(target)
        if waveform.ndim > 1:
            waveform = waveform.mean(dim=0)
        return waveform.float().cpu().numpy(), int(sampling_rate)
    except Exception as exc:
        torchaudio_error = exc

    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg:
        with tempfile.TemporaryDirectory() as tmp_dir:
            out_path = os.path.join(tmp_dir, "decoded.wav")
            input_arg = "pipe:0" if audio_bytes is not None else os.fspath(audio_source)
            proc = subprocess.run(
                [
                    ffmpeg,
                    "-nostdin",
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    input_arg,
                    "-ac",
                    "1",
                    "-c:a",
                    "pcm_f32le",
                    out_path,
                ],
                input=audio_bytes,
                capture_output=True,
                check=False,
            )
            if proc.returncode == 0:
                return _read_pcm_f32_wav(out_path)
            ffmpeg_error = (
                proc.stderr.decode("utf-8", errors="replace").strip()
                or f"exit code {proc.returncode}"
            )
    else:
        ffmpeg_error = "ffmpeg executable not found in PATH"

    raise RuntimeError(
        f"Failed to decode audio ({audio_source}). "
        f"soundfile error: {sf_error}; torchaudio error: {torchaudio_error}; "
        f"ffmpeg error: {ffmpeg_error}. "
        "Install torchaudio or ffmpeg, or convert the input audio to WAV/FLAC."
    ) from sf_error


def _load_audio(audio_url):
    """Load a waveform as a `(samples, sampling_rate)` pair.

    HuggingFace audio processors accept this tuple and handle resampling, so
    no model-specific resampling happens here.
    """
    if isinstance(audio_url, dict):
        audio_url = audio_url.get("url")
    if isinstance(audio_url, str) and audio_url.startswith("data:audio/"):
        try:
            _, encoded = audio_url.split(",", 1)
        except ValueError as exc:
            raise ValueError("Invalid data audio URL.") from exc
        try:
            audio_data = base64.b64decode(encoded, validate=True)
        except binascii.Error as exc:
            raise ValueError("Invalid base64 audio data.") from exc
        audio_id = f"data:audio:{hashlib.sha256(audio_data).hexdigest()}"
        samples, sampling_rate = _decode_audio(audio_id, audio_bytes=audio_data)
        return (samples, sampling_rate), audio_id
    samples, sampling_rate = _decode_audio(audio_url)
    return (samples, sampling_rate), audio_url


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
                audio, audio_id = _load_audio(item["audio_url"])
                audios.append(audio)
                audio_urls.append(audio_id)
            else:
                raise NotImplementedError("Unsupported multimodal input type")

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
