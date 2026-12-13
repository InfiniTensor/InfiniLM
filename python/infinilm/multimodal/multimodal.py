import base64
import binascii
import hashlib
import io
import shutil
import subprocess
import wave
from io import BytesIO
from typing import List, Union

from PIL import Image

# Audio decoding (benchmarked against the S4-3c official evaluation package):
#   1) 16 kHz mono 16-bit PCM WAV - the exact stdlib fast path (bit-identical
#      to the existing scoring convention);
#   2) other formats/sample rates (24 kHz WAV, MP3, stereo, ...) - ffmpeg
#      decodes to 16 kHz mono float32 (matching the HF audio_utils reference
#      path; when the system ffmpeg is missing or broken, fall back to the
#      static binary bundled with the pip-installed imageio-ffmpeg, probed
#      with `-version` before use);
#   3) WAV without ffmpeg - the general stdlib path (any width/channels,
#      linearly resampled to 16 kHz).
# Official evaluation-package audio: assets/audio/bajie.wav (24 kHz mono
# 16-bit) and Trump_WEF_2018_10s.mp3 (44.1 kHz stereo); both take path 2.


def _fetch_url_bytes(url: str) -> bytes:
    import urllib.request

    try:
        with urllib.request.urlopen(url, timeout=30) as response:
            return response.read()
    except Exception as exc:  # noqa: BLE001 - uniform fetch-error surface
        raise ValueError(f"Failed to fetch media URL {url!r}: {exc}") from exc


def _load_image(image_url):
    if isinstance(image_url, str) and image_url.startswith(("http://", "https://")):
        return Image.open(BytesIO(_fetch_url_bytes(image_url))).convert(
            "RGB"
        ), image_url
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


def _decode_wav_bytes(data: bytes):
    """16 kHz mono 16-bit PCM WAV -> float32 waveform ([-1,1]); the exact fast path."""
    import numpy as np

    with wave.open(io.BytesIO(data), "rb") as wav:
        if (
            wav.getframerate() != 16000
            or wav.getnchannels() != 1
            or wav.getsampwidth() != 2
        ):
            raise ValueError("not a 16 kHz mono 16-bit PCM WAV")
        pcm = np.frombuffer(wav.readframes(wav.getnframes()), dtype=np.int16)
    return pcm.astype("float32") / 32768.0


def _ffmpeg_exe():
    """Return an ffmpeg path that actually runs; missing or broken candidates
    (e.g. missing shared libraries) are skipped.

    Order: ffmpeg on the system PATH, then the static binary bundled with
    imageio-ffmpeg. The `-version` probe is required because "present" is not
    "usable" (measured on C500: /usr/bin/ffmpeg lacks libxcb-shm.so.0 and
    fails to load).
    """
    candidates = []
    exe = shutil.which("ffmpeg")
    if exe:
        candidates.append(exe)
    try:
        import imageio_ffmpeg

        candidates.append(imageio_ffmpeg.get_ffmpeg_exe())
    except Exception:  # noqa: BLE001  imageio-ffmpeg is an optional dependency
        pass
    for candidate in candidates:
        try:
            probe = subprocess.run(
                [candidate, "-version"], capture_output=True, timeout=10
            )
        except Exception:  # noqa: BLE001  present but not runnable
            continue
        if probe.returncode == 0:
            return candidate
    return None


def _ffmpeg_to_waveform(exe, input_args, input_data=None):
    import numpy as np

    cmd = list(input_args) + [
        "-f",
        "f32le",
        "-acodec",
        "pcm_f32le",
        "-ac",
        "1",
        "-ar",
        "16000",
        "pipe:1",
    ]
    try:
        proc = subprocess.run(cmd, input=input_data, capture_output=True, timeout=120)
    except Exception:  # noqa: BLE001  decode failures uniformly take the fallback
        return None
    if proc.returncode != 0 or not proc.stdout:
        return None
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def _ffmpeg_decode_bytes(data: bytes):
    """Any audio bytes -> ffmpeg -> 16 kHz mono float32; None when unavailable
    or failed."""
    exe = _ffmpeg_exe()
    if exe is None:
        return None
    return _ffmpeg_to_waveform(exe, [exe, "-v", "error", "-i", "pipe:0"], data)


def _ffmpeg_decode_path(path: str):
    """Local audio file path -> ffmpeg -> 16 kHz mono float32; None when
    unavailable or failed."""
    exe = _ffmpeg_exe()
    if exe is None:
        return None
    return _ffmpeg_to_waveform(exe, [exe, "-v", "error", "-i", path])


def _decode_wav_general(data: bytes):
    """General WAV fallback: any sample width/channels/rate -> 16 kHz mono
    float32 (linear resampling)."""
    import numpy as np

    with wave.open(io.BytesIO(data), "rb") as wav:
        channels = wav.getnchannels()
        rate = wav.getframerate()
        width = wav.getsampwidth()
        frames = wav.readframes(wav.getnframes())
    if width == 2:
        pcm = np.frombuffer(frames, dtype=np.int16).astype("float32") / 32768.0
    elif width == 1:
        pcm = (np.frombuffer(frames, dtype=np.uint8).astype("float32") - 128.0) / 128.0
    elif width == 4:
        pcm = np.frombuffer(frames, dtype=np.int32).astype("float32") / 2147483648.0
    else:
        raise ValueError(f"unsupported WAV sample width: {width} bytes")
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    if rate != 16000 and pcm.size:
        n_out = max(1, int(round(pcm.size * 16000.0 / rate)))
        x_old = np.linspace(0.0, 1.0, pcm.size, endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        pcm = np.interp(x_new, x_old, pcm).astype("float32")
    return pcm.astype("float32")


def _decode_audio_bytes(data: bytes):
    try:
        return _decode_wav_bytes(data)
    except Exception:  # noqa: BLE001  not a 16k mono WAV; take the general path
        pass
    waveform = _ffmpeg_decode_bytes(data)
    if waveform is not None:
        return waveform
    try:
        return _decode_wav_general(data)
    except Exception as exc:
        raise ValueError(
            "audio decode failed: 16 kHz mono 16-bit PCM WAV works without ffmpeg; "
            "other WAV rates / MP3 require ffmpeg "
            "(or `pip install imageio-ffmpeg` as a bundled fallback)"
        ) from exc


def _decode_audio_file(path: str):
    waveform = _ffmpeg_decode_path(path)
    if waveform is not None:
        return waveform
    with open(path, "rb") as audio_file:
        return _decode_audio_bytes(audio_file.read())


def _load_audio(audio_url):
    """Audio input: a predecoded array (float32 / 16 kHz mono), a data:audio
    URI, or a local audio path.

    Both local paths and data URIs support WAV (any sample rate/channels) and
    formats such as MP3 (via ffmpeg; WAV falls back to the general stdlib path
    when ffmpeg is absent). The output is always 16 kHz mono float32.
    """
    import numpy as np

    if hasattr(audio_url, "detach"):  # torch.Tensor
        audio_url = audio_url.detach().cpu().numpy()
    if isinstance(audio_url, (list, tuple)):
        audio_url = np.asarray(audio_url, dtype=np.float32)
    if isinstance(audio_url, np.ndarray):
        waveform = audio_url.astype(np.float32, copy=False).reshape(-1)
        return waveform, f"predecoded_audio:{waveform.size}"

    if isinstance(audio_url, str) and audio_url.startswith(("http://", "https://")):
        return _decode_audio_bytes(_fetch_url_bytes(audio_url)), audio_url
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
        return _decode_audio_bytes(audio_data), audio_id

    if isinstance(audio_url, str):
        return _decode_audio_file(audio_url), audio_url

    raise ValueError("Invalid audio URL.")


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
                    "Only image/video/audio input is supported for now"
                )

    return {
        "images": images,
        "image_urls": image_urls,
        "videos": videos,
        "video_urls": video_urls,
        "audios": audios,
        "audio_urls": audio_urls,
    }
