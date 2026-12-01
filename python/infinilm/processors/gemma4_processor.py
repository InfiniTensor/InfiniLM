"""Gemma 4 multimodal processor (Text + Image + Audio) for InfiniLM."""

from __future__ import annotations

import json
import math
import os
from typing import Any

import numpy as np
import torch
from transformers import AutoProcessor, AutoTokenizer
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _find_token_bounds(token_ids: list[int], target_token_id: int) -> list[list[int]]:
    """Find contiguous [start, end) spans of `target_token_id` in `token_ids`."""
    bounds: list[list[int]] = []
    i = 0
    n = len(token_ids)
    while i < n:
        if token_ids[i] == target_token_id:
            start = i
            while i < n and token_ids[i] == target_token_id:
                i += 1
            bounds.append([start, i])
        else:
            i += 1
    return bounds


class Gemma4Processor(BasicLLMProcessor):
    """Gemma 4 多模态处理器：兼容 transformers 4.x/5.x，统一处理文本、动态分辨率图像与变长音频。"""

    def __init__(self, model_dir_path: str):
        self.model_dir_path = model_dir_path
        self.dtype = torch.bfloat16
        self.boi_token_id = 255999
        self.boa_token_id = 256000
        self.image_token_id = 258880
        self.audio_token_id = 258881
        self.eoi_token_id = 258882
        self.eoa_token_id = 258883
        self.patch_size = 16
        self.pooling_kernel_size = 3
        self.vision_soft_tokens_per_image = 280
        self.has_audio = False

        config_path = os.path.join(model_dir_path, "config.json")
        if os.path.exists(config_path):
            with open(config_path, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            dtype_name = cfg.get("dtype") or cfg.get("torch_dtype") or "bfloat16"
            self.dtype = getattr(torch, str(dtype_name), torch.bfloat16)
            self.boi_token_id = int(cfg.get("boi_token_id", 255999))
            self.boa_token_id = int(cfg.get("boa_token_id", 256000))
            self.image_token_id = int(cfg.get("image_token_id", 258880))
            self.audio_token_id = int(cfg.get("audio_token_id", 258881))
            self.eoi_token_id = int(cfg.get("eoi_token_id", 258882))
            self.eoa_token_id = int(cfg.get("eoa_token_id", 258883))
            self.vision_soft_tokens_per_image = int(
                cfg.get("vision_soft_tokens_per_image", 280)
            )
            vc = cfg.get("vision_config") or {}
            self.patch_size = int(vc.get("patch_size", 16))
            self.pooling_kernel_size = int(vc.get("pooling_kernel_size", 3))
            self.has_audio = isinstance(cfg.get("audio_config"), dict)

        try:
            self.processor = AutoProcessor.from_pretrained(
                model_dir_path, trust_remote_code=True
            )
            self.tokenizer = self.processor.tokenizer
        except Exception:
            self.processor = None
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    model_dir_path, trust_remote_code=True
                )
            except Exception:
                self.tokenizer = None

    def _preprocess_images_fallback(
        self, images: list[Any]
    ) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
        """Standalone image patchifier matching Gemma4 aspect-ratio preserving resize."""
        pixel_values_list: list[torch.Tensor] = []
        tgt_sizes_list: list[torch.Tensor] = []
        max_patches = self.vision_soft_tokens_per_image * (self.pooling_kernel_size**2)
        side_unit = self.patch_size * self.pooling_kernel_size

        for img in images:
            w, h = img.size
            target_px = max_patches * (self.patch_size**2)
            scale = math.sqrt(target_px / max(1, w * h))
            new_h = max(side_unit, (int(round(h * scale)) // side_unit) * side_unit)
            new_w = max(side_unit, (int(round(w * scale)) // side_unit) * side_unit)
            while (new_h // self.patch_size) * (new_w // self.patch_size) > max_patches:
                if new_h >= new_w and new_h > side_unit:
                    new_h -= side_unit
                elif new_w > side_unit:
                    new_w -= side_unit
                else:
                    break

            resized = img.resize((new_w, new_h))
            arr = np.asarray(resized, dtype=np.float32) / 255.0  # [H, W, 3]
            arr = torch.from_numpy(arr).permute(2, 0, 1).to(self.dtype)  # [3, H, W]
            pixel_values_list.append(arr.unsqueeze(0))
            tgt_sizes_list.append(
                torch.tensor(
                    [new_h // self.patch_size, new_w // self.patch_size],
                    dtype=torch.int64,
                )
            )
        return pixel_values_list, tgt_sizes_list

    def _preprocess_audios_fallback(self, audios: list[Any]) -> list[torch.Tensor]:
        """Standalone log-mel spectrogram extractor (128 bins, 16kHz, 10ms hop)."""
        import torchaudio

        feats: list[torch.Tensor] = []
        for item in audios:
            waveform, sr = item
            if sr != 16000:
                waveform = torchaudio.functional.resample(waveform, sr, 16000)
            if waveform.ndim == 2 and waveform.shape[0] > 1:
                waveform = waveform.mean(dim=0, keepdim=True)
            mel = torchaudio.compliance.kaldi.fbank(
                waveform,
                num_mel_bins=128,
                sample_frequency=16000,
                frame_length=25.0,
                frame_shift=10.0,
                use_energy=False,
            )
            feats.append(mel.to(self.dtype))
        return feats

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
        if videos:
            raise NotImplementedError("Gemma4Processor: video input is not supported")
        if audios and not self.has_audio:
            raise ValueError(
                "Audio input provided to a Gemma 4 model without audio_config"
            )

        if not images and not audios:
            if self.tokenizer is None:
                raise RuntimeError("Gemma4Processor: tokenizer is not loaded")
            return self.tokenizer(
                prompt, return_tensors=return_tensors, add_special_tokens=False
            )

        if self.processor is not None:
            media_kwargs = {}
            if images:
                media_kwargs["images"] = images
            if audios:
                media_kwargs["audio"] = audios
            results = self.processor(
                text=prompt,
                return_tensors=return_tensors or "pt",
                **media_kwargs,
                **kwargs,
            )
            return dict(results)

        if self.tokenizer is None:
            raise RuntimeError(
                "Gemma4Processor: neither AutoProcessor nor AutoTokenizer is available"
            )

        enc = self.tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        out: dict[str, Any] = {"input_ids": enc["input_ids"]}
        if images:
            pv, tgt = self._preprocess_images_fallback(images)
            out["pixel_values"] = pv
            out["tgt_sizes"] = tgt
        if audios:
            out["input_features"] = self._preprocess_audios_fallback(audios)
        return out

    @override
    def build_model_inputs(self, scheduler_output, **kwargs) -> dict:
        if isinstance(scheduler_output, StaticSchedulerOutput):
            model_inputs = super().build_model_inputs(scheduler_output, **kwargs)
            is_prefill = bool(
                scheduler_output.num_cached_tokens
                and scheduler_output.num_cached_tokens[0] == 0
            )
            if not is_prefill:
                return model_inputs

            # Attach multimodal tensors on prefill
            pv_list, ib_list, tgt_list, img_req_ids = [], [], [], []
            af_list, ab_list, aud_req_ids = [], [], []
            for req_idx, req in enumerate(scheduler_output.requests):
                proc = getattr(req, "processed_inputs", None) or {}
                toks = list(req.input_ids)
                if proc.get("pixel_values"):
                    bounds = _find_token_bounds(toks, self.image_token_id)
                    pvs = proc["pixel_values"]
                    tgts = proc.get("tgt_sizes", [])
                    for idx, pv in enumerate(pvs):
                        pv_list.append(pv)
                        if idx < len(tgts):
                            tgt_list.append(tgts[idx])
                        if idx < len(bounds):
                            ib_list.append(
                                torch.tensor([bounds[idx]], dtype=torch.int64)
                            )
                        img_req_ids.append(req_idx)
                if proc.get("input_features"):
                    abounds = _find_token_bounds(toks, self.audio_token_id)
                    afs = proc["input_features"]
                    for idx, af in enumerate(afs):
                        af_list.append(af)
                        if idx < len(abounds):
                            ab_list.append(
                                torch.tensor([abounds[idx]], dtype=torch.int64)
                            )
                        aud_req_ids.append(req_idx)

            if pv_list:
                model_inputs["pixel_values"] = pv_list
                if ib_list:
                    model_inputs["image_bound"] = ib_list
                if tgt_list:
                    model_inputs["tgt_sizes"] = tgt_list
                model_inputs["image_req_ids"] = img_req_ids
            if af_list:
                model_inputs["audio_features"] = af_list
                if ab_list:
                    model_inputs["audio_bound"] = ab_list
                model_inputs["audio_req_ids"] = aud_req_ids
            return model_inputs

        if isinstance(scheduler_output, SchedulerOutput):
            return super().build_model_inputs(scheduler_output, **kwargs)

        raise TypeError(f"Unsupported scheduler_output type: {type(scheduler_output)}")
