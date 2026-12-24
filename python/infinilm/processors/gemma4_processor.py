import base64
import io
import json
import os
import shutil
import subprocess
import wave

import numpy as np
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor
from .processor import register_processor

_POLYPHASE_FIR_CACHE: dict[tuple[int, int], tuple[int, "object"]] = {}


def _resample_to_16k(data: np.ndarray, rate: int) -> np.ndarray:
    if rate == 16000 or data.size == 0:
        return data.astype(np.float32, copy=False)
    try:
        from scipy.signal import firwin, resample_poly

        gcd = int(np.gcd(rate, 16000))
        up, down = 16000 // gcd, rate // gcd
        # Fast multithreaded PyTorch polyphase conv1d matching scipy.signal.resample_poly
        # (Kaiser beta=5.0, max_diff < 1e-7) for common ratios such as 24k/32k/48k -> 16k.
        if up <= 4 and data.size >= 4096:
            try:
                import torch

                key = (up, down)
                cached = _POLYPHASE_FIR_CACHE.get(key)
                if cached is None:
                    max_rate = max(up, down)
                    half_len = 10 * max_rate
                    h = (
                        firwin(2 * half_len + 1, 1.0 / max_rate, window=("kaiser", 5.0))
                        * up
                    )
                    k_t = torch.from_numpy(h[::-1].copy()).float().view(1, 1, -1)
                    cached = (half_len, k_t)
                    _POLYPHASE_FIR_CACHE[key] = cached
                half_len, k_t = cached
                prev_t = torch.get_num_threads()
                passive = (
                    os.environ.get("OMP_WAIT_POLICY", "").upper() == "PASSIVE"
                    or os.environ.get("KMP_BLOCKTIME") == "0"
                )
                tgt_t = min(32 if passive else 4, os.cpu_count() or 1)
                if prev_t < tgt_t:
                    torch.set_num_threads(tgt_t)
                try:
                    x_t = torch.from_numpy(np.ascontiguousarray(data, dtype=np.float32))
                    n = x_t.numel()
                    x_up = torch.zeros((1, 1, n * up), dtype=torch.float32)
                    x_up[0, 0, ::up] = x_t
                    y = torch.nn.functional.conv1d(
                        x_up, k_t, stride=down, padding=half_len
                    )
                    out_len = (n * up + down - 1) // down
                    return y[0, 0, :out_len].numpy().copy()
                finally:
                    if prev_t < tgt_t:
                        torch.set_num_threads(prev_t)
            except Exception:
                pass
        return resample_poly(data, up, down).astype(np.float32)
    except Exception:
        target_len = max(1, int(round(data.shape[0] * 16000.0 / float(rate))))
        x_old = np.linspace(0.0, 1.0, num=data.shape[0], endpoint=False)
        x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
        return np.interp(x_new, x_old, data).astype(np.float32)


def _decode_wav_bytes(raw: bytes) -> np.ndarray:
    with wave.open(io.BytesIO(raw), "rb") as wf:
        channels = wf.getnchannels()
        width = wf.getsampwidth()
        rate = wf.getframerate()
        frames = wf.readframes(wf.getnframes())
    if width == 2:
        data = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        data = np.frombuffer(frames, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        data = (
            np.frombuffer(frames, dtype=np.uint8).astype(np.float32) - 128.0
        ) / 128.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width}")
    if channels > 1:
        data = data.reshape(-1, channels).mean(axis=1)
    return _resample_to_16k(data, rate)


def _decode_with_ffmpeg(
    path: str | None = None, raw: bytes | None = None
) -> np.ndarray:
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        raise RuntimeError("ffmpeg not found in PATH")
    src = path if path is not None else "pipe:0"
    cmd = [
        ffmpeg_bin,
        "-nostdin",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        src,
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
    proc = subprocess.run(
        cmd,
        input=raw,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if proc.returncode != 0:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"ffmpeg failed to decode audio: {err}")
    return np.frombuffer(proc.stdout, dtype="<f4").copy()


def _decode_audio_bytes(raw: bytes) -> np.ndarray:
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WAVE":
        return _decode_wav_bytes(raw)
    try:
        return _decode_with_ffmpeg(raw=raw)
    except Exception:
        pass
    try:
        import soundfile as sf

        data, rate = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return _resample_to_16k(data, int(rate))
    except Exception:
        pass
    try:
        import librosa

        data, _ = librosa.load(io.BytesIO(raw), sr=16000, mono=True)
        return np.asarray(data, dtype=np.float32)
    except Exception as exc:
        raise RuntimeError(
            "Unable to decode non-WAV audio bytes; install ffmpeg, soundfile, or librosa"
        ) from exc


def _load_audio(value):
    if value is None:
        return None
    if isinstance(value, bytes):
        return _decode_audio_bytes(value)
    if isinstance(value, (np.ndarray, list, tuple)):
        return np.asarray(value, dtype=np.float32)
    if isinstance(value, str) and value.startswith("data:audio/"):
        _, encoded = value.split(",", 1)
        return _decode_audio_bytes(base64.b64decode(encoded))
    if isinstance(value, str):
        path = value[7:] if value.startswith("file://") else value
        with open(path, "rb") as f:
            header = f.read(12)
        if len(header) >= 12 and header[:4] == b"RIFF" and header[8:12] == b"WAVE":
            with open(path, "rb") as f:
                return _decode_wav_bytes(f.read())
        try:
            return _decode_with_ffmpeg(path=path)
        except Exception:
            with open(path, "rb") as f:
                return _decode_audio_bytes(f.read())
    raise TypeError(f"Unsupported audio input type: {type(value)}")


@register_processor("gemma4")
class Gemma4Processor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        from transformers import AutoProcessor

        with open(f"{model_dir_path}/config.json", "r") as f:
            config = json.load(f)
        self.config = config
        self.hf_processor = AutoProcessor.from_pretrained(
            model_dir_path, trust_remote_code=True
        )
        self.tokenizer = getattr(self.hf_processor, "tokenizer", self.hf_processor)
        self.image_token_id = int(
            config.get(
                "image_token_id", self.tokenizer.convert_tokens_to_ids("<|image|>")
            )
        )
        self.audio_token_id = int(
            config.get(
                "audio_token_id",
                self.tokenizer.convert_tokens_to_ids("<|audio|>"),
            )
        )
        dtype_name = config.get("dtype") or config.get("torch_dtype") or "bfloat16"
        import torch

        self.dtype = getattr(torch, str(dtype_name))
        vision_config = config.get("vision_config") or {}
        self.pooling_kernel_size = int(vision_config.get("pooling_kernel_size", 3))
        self._install_fast_audio_mel()

    def _install_fast_audio_mel(self):
        fe = getattr(self.hf_processor, "feature_extractor", None)
        if fe is None or not hasattr(fe, "_extract_spectrogram"):
            return
        if not all(
            hasattr(fe, attr)
            for attr in (
                "window",
                "mel_filters",
                "frame_length",
                "hop_length",
                "fft_length",
                "preemphasis",
                "mel_floor",
                "dither",
                "input_scale_factor",
            )
        ):
            return
        import torch

        win_t = torch.from_numpy(np.ascontiguousarray(fe.window, dtype=np.float32))
        mel_t = torch.from_numpy(np.ascontiguousarray(fe.mel_filters, dtype=np.float32))
        mean_t = (
            torch.from_numpy(np.ascontiguousarray(fe.per_bin_mean, dtype=np.float32))
            if getattr(fe, "per_bin_mean", None) is not None
            else None
        )
        std_t = (
            torch.from_numpy(np.ascontiguousarray(fe.per_bin_stddev, dtype=np.float32))
            if getattr(fe, "per_bin_stddev", None) is not None
            else None
        )
        orig_extract = fe._extract_spectrogram

        def _fast_extract_spectrogram(waveform: np.ndarray, attention_mask: np.ndarray):
            if fe.dither > 0.0:
                return orig_extract(waveform, attention_mask)
            w_np = np.ascontiguousarray(waveform, dtype=np.float32)
            if w_np.ndim == 1:
                w = torch.from_numpy(w_np).unsqueeze(0)
            else:
                w = torch.from_numpy(w_np)
            if fe.input_scale_factor != 1.0:
                w = w * fe.input_scale_factor
            pad_left = fe.frame_length // 2
            w = torch.nn.functional.pad(w, (pad_left, 0))
            attn_pad = np.pad(
                attention_mask, (pad_left, 0), mode="constant", constant_values=0
            )
            frame_size_for_unfold = fe.frame_length + 1
            frames = w.unfold(-1, frame_size_for_unfold, fe.hop_length)
            if fe.preemphasis > 0.0:
                if getattr(fe, "preemphasis_htk_flavor", True):
                    first_in = frames[..., :1] * (1.0 - fe.preemphasis)
                    rest_in = frames[..., 1:-1] - fe.preemphasis * frames[..., :-2]
                    frames = torch.cat([first_in, rest_in], dim=-1)
                else:
                    frames = frames[..., 1:] - fe.preemphasis * frames[..., :-1]
            else:
                frames = frames[..., :-1]
            frames = frames * win_t
            stft = torch.fft.rfft(frames, n=fe.fft_length, dim=-1)
            mag = stft.abs()
            mel_spec = torch.matmul(mag, mel_t)
            log_mel = torch.log(mel_spec + fe.mel_floor)
            if mean_t is not None:
                log_mel = log_mel - mean_t
            if std_t is not None:
                log_mel = log_mel / std_t
            mel_spectrogram = log_mel.squeeze(0).numpy()
            num_mel_frames = mel_spectrogram.shape[0]
            frame_end_indices = (
                np.arange(num_mel_frames) * fe.hop_length + frame_size_for_unfold - 1
            )
            mask = attn_pad[frame_end_indices].astype(bool)
            return mel_spectrogram, mask

        fe._extract_spectrogram = _fast_extract_spectrogram

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized = []
        for message in conversation:
            content = message.get("content")
            if not isinstance(content, list):
                normalized.append(message)
                continue
            items = []
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    items.append({"type": "text", "text": item.get("text", "")})
                elif item_type in ("image_url", "image"):
                    items.append({"type": "image"})
                elif item_type in ("audio_url", "audio"):
                    items.append({"type": "audio"})
                elif item_type in ("video_url", "video"):
                    items.append({"type": "video"})
                else:
                    raise NotImplementedError(
                        f"Unsupported Gemma4 content type: {item_type}"
                    )
            normalized.append({"role": message.get("role", "user"), "content": items})
        return self.hf_processor.apply_chat_template(
            normalized,
            tokenize=False,
            add_generation_prompt=add_generation_prompt,
            **kwargs,
        )

    @override
    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors: str = None,
        **kwargs,
    ) -> dict:
        if not images and not videos and not audios:
            return self.tokenizer(
                prompt,
                add_special_tokens=False,
                return_tensors=return_tensors,
            )
        if videos:
            raise NotImplementedError("Gemma4 video input is not supported yet")
        audios = [_load_audio(a) for a in (audios or [])]
        kwargs.pop("chat_messages", None)
        kwargs.pop("chat_template_kwargs", None)
        mode = return_tensors or "pt"
        import torch

        prev_threads = torch.get_num_threads()
        passive = (
            os.environ.get("OMP_WAIT_POLICY", "").upper() == "PASSIVE"
            or os.environ.get("KMP_BLOCKTIME") == "0"
        )
        target_threads = min(32 if passive else 4, os.cpu_count() or 1)
        boost_threads = bool(images or audios) and prev_threads < target_threads
        if boost_threads:
            torch.set_num_threads(target_threads)
        try:
            processed = self.hf_processor(
                text=prompt,
                images=images or None,
                audio=audios or None,
                return_tensors=mode,
            )
        finally:
            if boost_threads:
                torch.set_num_threads(prev_threads)
        return processed

    @override
    def get_tokenizer(self):
        return self.tokenizer

    @staticmethod
    def _iter_spans(prompt_token_ids, target_id):
        spans = []
        i = 0
        n = len(prompt_token_ids)
        while i < n:
            if int(prompt_token_ids[i]) != target_id:
                i += 1
                continue
            start = i
            while i < n and int(prompt_token_ids[i]) == target_id:
                i += 1
            spans.append((start, i))
        return spans

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        image_ids = list(image_ids or [])
        audio_ids = list(audio_ids or [])
        entries = []
        img_i = 0
        for start, end in self._iter_spans(prompt_token_ids, self.image_token_id):
            ident = image_ids[img_i] if img_i < len(image_ids) else f"image:{img_i}"
            entries.append(
                {"start_index": start, "end_index": end - 1, "identifier": ident}
            )
            img_i += 1
        aud_i = 0
        for start, end in self._iter_spans(prompt_token_ids, self.audio_token_id):
            ident = audio_ids[aud_i] if aud_i < len(audio_ids) else f"audio:{aud_i}"
            entries.append(
                {"start_index": start, "end_index": end - 1, "identifier": ident}
            )
            aud_i += 1
        entries.sort(key=lambda item: item["start_index"])
        return entries

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        model_inputs = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        self._append_gemma4_media_inputs(model_inputs, scheduler_output)
        return model_inputs

    def _append_gemma4_media_inputs(self, model_inputs, scheduler_output):
        if not getattr(scheduler_output, "is_prefill", True):
            return

        import torch

        from .. import _core as infinicore

        pixel_values = []
        bounds = []
        metadata = []
        req_ids = []
        for req_id, req in enumerate(scheduler_output.scheduled_requests):
            processed = req.processed_inputs
            if processed is None:
                continue
            if not any(
                key in processed
                for key in ("pixel_values", "input_features", "input_features_mask")
            ):
                continue
            num_cached = (
                scheduler_output.prefix_hit_len
                if isinstance(scheduler_output, StaticSchedulerOutput)
                else req.num_local_cached_tokens
            )
            if num_cached != 0:
                raise RuntimeError(
                    "Gemma4 multimodal prefill does not support partially cached prompts"
                )
            prompt_ids = req.get_input_tokens()
            img_spans = self._iter_spans(prompt_ids, self.image_token_id)
            aud_spans = self._iter_spans(prompt_ids, self.audio_token_id)

            if img_spans:
                pv_all = processed["pixel_values"]
                pos_all = processed["image_position_ids"]
                if not isinstance(pv_all, torch.Tensor):
                    pv_all = torch.as_tensor(pv_all)
                if not isinstance(pos_all, torch.Tensor):
                    pos_all = torch.as_tensor(pos_all)
                if len(img_spans) > pv_all.shape[0]:
                    raise RuntimeError(
                        "Not enough image features for Gemma4 image spans"
                    )
                for img_i, (start, end) in enumerate(img_spans):
                    pv = pv_all[img_i]
                    pos = pos_all[img_i]
                    valid = (pos != -1).all(dim=-1)
                    pv_valid = pv[valid]
                    pos_valid = pos[valid]
                    expected = pos_valid.shape[0] // (self.pooling_kernel_size**2)
                    if expected != end - start:
                        raise RuntimeError(
                            f"Gemma4 image token mismatch: span={end - start}, expected={expected}"
                        )
                    prev_t = torch.get_num_threads()
                    passive_t = (
                        os.environ.get("OMP_WAIT_POLICY", "").upper() == "PASSIVE"
                        or os.environ.get("KMP_BLOCKTIME") == "0"
                    )
                    tgt_t = min(32 if passive_t else 4, os.cpu_count() or 1)
                    if prev_t < tgt_t:
                        torch.set_num_threads(tgt_t)
                    try:
                        pv_f32 = (
                            pv_valid
                            if pv_valid.dtype == torch.float32
                            else pv_valid.to(torch.float32)
                        )
                        pv_scaled = pv_f32.mul(2.0).sub_(1.0).to(self.dtype)
                    finally:
                        if prev_t < tgt_t:
                            torch.set_num_threads(prev_t)
                    pixel_values.append(infinicore.from_torch(pv_scaled.contiguous()))
                    bounds.append(
                        infinicore.from_torch(
                            torch.tensor([start, end], dtype=torch.int64)
                        )
                    )
                    metadata.append(
                        infinicore.from_torch(pos_valid.to(torch.int64).contiguous())
                    )
                    req_ids.append(req_id)

            if aud_spans:
                feats_all = processed["input_features"]
                mask_all = processed["input_features_mask"]
                if not isinstance(feats_all, torch.Tensor):
                    feats_all = torch.as_tensor(feats_all)
                if not isinstance(mask_all, torch.Tensor):
                    mask_all = torch.as_tensor(mask_all)
                if len(aud_spans) > feats_all.shape[0]:
                    raise RuntimeError(
                        "Not enough audio features for Gemma4 audio spans"
                    )
                for aud_i, (start, end) in enumerate(aud_spans):
                    feats = feats_all[aud_i].to(self.dtype).contiguous()
                    mask = mask_all[aud_i].to(self.dtype).contiguous()
                    pixel_values.append(infinicore.from_torch(feats))
                    bounds.append(
                        infinicore.from_torch(
                            torch.tensor([start, end], dtype=torch.int64)
                        )
                    )
                    metadata.append(infinicore.from_torch(mask))
                    req_ids.append(req_id)

        if pixel_values:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["image_bound"] = bounds
            model_inputs["image_grid_thw"] = metadata
            model_inputs["image_req_ids"] = req_ids
