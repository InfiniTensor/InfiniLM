"""Processor for the encoder-free Gemma 4 Unified model (`model_type=gemma4_unified`).

The HuggingFace processor expands one placeholder token per image/audio into a
run of soft tokens.  This processor keeps that expanded token stream, strips
padded image patches / audio frames, and emits device tensors together with the
`[start, end)` spans consumed by `Gemma4UnifiedForConditionalGeneration`.
"""

import json
import os

import torch
from transformers import AutoProcessor, AutoTokenizer
from typing_extensions import override

from .. import _core as infinicore
from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _token_spans(token_ids, token_id):
    spans = []
    start = None
    for index, value in enumerate(token_ids):
        if int(value) == token_id:
            if start is None:
                start = index
        elif start is not None:
            spans.append((start, index))
            start = None
    if start is not None:
        spans.append((start, len(token_ids)))
    return spans


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        with open(os.path.join(model_dir_path, "config.json"), "r") as file:
            config = json.load(file)
        self.config = config
        self.image_token_id = int(config.get("image_token_id", 258880))
        self.audio_token_id = int(config.get("audio_token_id", 258881))
        self.patch_size = int(config.get("vision_config", {}).get("patch_size", 16))
        self.pooling_kernel_size = int(
            config.get("vision_config", {}).get("pooling_kernel_size", 3)
        )
        dtype_name = config.get("dtype", config.get("torch_dtype", "bfloat16"))
        self.feature_dtype = getattr(torch, str(dtype_name))
        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, trust_remote_code=True
        )
        self.tokenizer = getattr(self.processor, "tokenizer", None)
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(
                model_dir_path, trust_remote_code=True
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
        if videos:
            raise NotImplementedError(
                "Gemma4Unified currently supports text, image and audio only"
            )
        if not images and not audios:
            return self.tokenizer(
                prompt, return_tensors=return_tensors, add_special_tokens=False
            )

        audio_arg = None
        if audios:
            import torchaudio

            target_sr = getattr(
                getattr(self.processor, "feature_extractor", None),
                "sampling_rate",
                16000,
            )
            audio_arg = []
            for entry in audios:
                if isinstance(entry, tuple):
                    samples, sr = entry
                else:
                    samples, sr = entry, target_sr
                if sr != target_sr and len(samples) > 0:
                    waveform = torch.from_numpy(samples).float()
                    waveform = torchaudio.functional.resample(waveform, sr, target_sr)
                    samples = waveform.numpy()
                audio_arg.append(samples)

        result = self.processor(
            text=prompt,
            images=images if images else None,
            audio=audio_arg,
            return_tensors=return_tensors or "pt",
            **kwargs,
        )
        input_ids = result["input_ids"]
        if input_ids.ndim == 1:
            input_ids = input_ids.unsqueeze(0)
        token_ids = input_ids[0].tolist()

        image_bound = []
        pixel_values = []
        pixel_position_ids = []
        for start, end in _token_spans(token_ids, self.image_token_id):
            index = len(image_bound)
            if images is None or index >= len(images):
                raise RuntimeError("Gemma4Unified has more image spans than images")
            pixels = result["pixel_values"][index]
            positions = result["image_position_ids"][index]
            if pixels.shape[0] != positions.shape[0]:
                raise RuntimeError("Gemma4Unified image patch count mismatch")
            valid = (positions != -1).all(dim=-1)
            pixels = pixels[valid].to(self.feature_dtype)
            positions = positions[valid].to(torch.int64)
            if pixels.shape[0] != end - start:
                raise RuntimeError(
                    "Gemma4Unified image soft-token count does not match placeholders"
                )
            flat_positions = positions * 2 + torch.arange(
                2, dtype=torch.int64, device=positions.device
            )
            pixel_values.append(pixels)
            pixel_position_ids.append(flat_positions)
            image_bound.append(torch.tensor([start, end], dtype=torch.int64))

        audio_bound = []
        audio_features = []
        for start, end in _token_spans(token_ids, self.audio_token_id):
            index = len(audio_bound)
            if audios is None or index >= len(audios):
                raise RuntimeError("Gemma4Unified has more audio spans than audios")
            features = result["input_features"][index]
            mask = result["input_features_mask"][index].to(torch.bool)
            features = features[mask].to(self.feature_dtype)
            if features.shape[0] != end - start:
                raise RuntimeError(
                    "Gemma4Unified audio soft-token count does not match placeholders"
                )
            audio_features.append(features)
            audio_bound.append(torch.tensor([start, end], dtype=torch.int64))

        if len(image_bound) != len(images or []) or len(audio_bound) != len(
            audios or []
        ):
            raise RuntimeError(
                "Gemma4Unified media count does not match prompt placeholders"
            )

        result["input_ids"] = input_ids
        if pixel_values:
            result["pixel_values"] = pixel_values
            result["pixel_position_ids"] = pixel_position_ids
            result["image_bound"] = torch.stack(image_bound)
            result["audio_features"] = audio_features if audio_features else None
            result["audio_bound"] = torch.stack(audio_bound) if audio_bound else None
        elif audio_features:
            result["audio_features"] = audio_features
            result["audio_bound"] = torch.stack(audio_bound)
        return result

    @override
    def apply_chat_template(self, conversation, **kwargs):
        normalized = []
        for message in conversation:
            content = message.get("content") if isinstance(message, dict) else None
            if not isinstance(content, list):
                normalized.append(message)
                continue

            normalized_content = []
            for item in content:
                item_type = item.get("type") if isinstance(item, dict) else None
                if item_type in ("image_url", "audio_url"):
                    media = item[item_type]
                    normalized_content.append(
                        {
                            "type": item_type.removesuffix("_url"),
                            "url": media["url"] if isinstance(media, dict) else media,
                        }
                    )
                else:
                    normalized_content.append(item)
            normalized.append({**message, "content": normalized_content})

        if getattr(self.tokenizer, "chat_template", None):
            return self.tokenizer.apply_chat_template(normalized, **kwargs)

        return self._format_gemma4_turns(
            normalized,
            add_generation_prompt=bool(kwargs.get("add_generation_prompt", False)),
            tokenize=bool(kwargs.get("tokenize", True)),
            enable_thinking=bool(kwargs.get("enable_thinking", False)),
        )

    def _format_gemma4_turns(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        enable_thinking: bool = False,
    ):
        bos = getattr(self.tokenizer, "bos_token", None) or "<bos>"
        image_token = getattr(self.tokenizer, "image_token", None) or "<|image|>"
        audio_token = getattr(self.tokenizer, "audio_token", None) or "<|audio|>"
        parts = [bos]
        for message in conversation:
            role = message.get("role", "user") if isinstance(message, dict) else "user"
            if role == "assistant":
                role = "model"
            content = message.get("content", "") if isinstance(message, dict) else ""
            if isinstance(content, list):
                chunks = []
                for item in content:
                    if not isinstance(item, dict):
                        chunks.append(str(item))
                        continue
                    item_type = item.get("type")
                    if item_type == "text":
                        chunks.append(str(item.get("text", "")))
                    elif item_type == "image":
                        chunks.append(image_token)
                    elif item_type == "audio":
                        chunks.append(audio_token)
                    elif item_type == "video":
                        raise NotImplementedError(
                            "Gemma4Unified currently supports text, image and audio only"
                        )
                body = "".join(chunks)
            else:
                body = str(content)
            parts.append(f"<|turn>{role}\n{body}<turn|>\n")
        if add_generation_prompt:
            parts.append("<|turn>model\n")
            if not enable_thinking:
                parts.append("<|channel>thought\n<channel|>")
        text = "".join(parts)
        if tokenize:
            return self.tokenizer.encode(text, add_special_tokens=False)
        return text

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
        if (
            isinstance(scheduler_output, (SchedulerOutput, StaticSchedulerOutput))
            and scheduler_output.is_prefill
        ):
            self._append_multimodal_inputs(model_inputs, scheduler_output)
        return model_inputs

    def _append_multimodal_inputs(self, model_inputs, scheduler_output):
        pixel_values = []
        pixel_position_ids = []
        image_bound = []
        audio_features = []
        audio_bound = []

        for request in scheduler_output.scheduled_requests:
            processed = request.processed_inputs
            if processed is None:
                continue
            num_cached = request.num_local_cached_tokens

            bounds = processed.get("image_bound")
            if bounds is not None and "pixel_values" in processed:
                bounds = torch.as_tensor(bounds, dtype=torch.int64)
                if bounds.ndim == 1:
                    bounds = bounds.unsqueeze(0)
                pixels = processed["pixel_values"]
                positions = processed["pixel_position_ids"]
                for index, bound in enumerate(bounds):
                    start, end = int(bound[0]), int(bound[1])
                    if end <= num_cached:
                        continue
                    if start < num_cached:
                        raise RuntimeError(
                            "Gemma4Unified cannot partially cache an image span"
                        )
                    pixel_values.append(
                        infinicore.from_torch(pixels[index].to(self.feature_dtype))
                    )
                    # Patch coordinates are independent of token-cache offsets.
                    pixel_position_ids.append(
                        infinicore.from_torch(positions[index].to(torch.int64))
                    )
                    image_bound.append(
                        infinicore.from_torch(
                            torch.tensor(
                                [start - num_cached, end - num_cached],
                                dtype=torch.int64,
                            )
                        )
                    )

            bounds = processed.get("audio_bound")
            if bounds is not None and processed.get("audio_features") is not None:
                bounds = torch.as_tensor(bounds, dtype=torch.int64)
                if bounds.ndim == 1:
                    bounds = bounds.unsqueeze(0)
                features = processed["audio_features"]
                for index, bound in enumerate(bounds):
                    start, end = int(bound[0]), int(bound[1])
                    if end <= num_cached:
                        continue
                    if start < num_cached:
                        raise RuntimeError(
                            "Gemma4Unified cannot partially cache an audio span"
                        )
                    audio_features.append(
                        infinicore.from_torch(features[index].to(self.feature_dtype))
                    )
                    audio_bound.append(
                        infinicore.from_torch(
                            torch.tensor(
                                [start - num_cached, end - num_cached],
                                dtype=torch.int64,
                            )
                        )
                    )

        if pixel_values:
            model_inputs["pixel_values"] = pixel_values
            model_inputs["pixel_position_ids"] = pixel_position_ids
            model_inputs["image_bound"] = image_bound
        if audio_features:
            model_inputs["audio_features"] = audio_features
            model_inputs["audio_bound"] = audio_bound

    @override
    def get_mm_token_index_list(
        self,
        prompt_token_ids,
        image_ids=None,
        video_ids=None,
        audio_ids=None,
        **kwargs,
    ):
        if video_ids:
            raise NotImplementedError(
                "Gemma4Unified does not support video in this milestone"
            )
        image_ids = image_ids or []
        audio_ids = audio_ids or []
        spans = []
        image_index = 0
        for start, end in _token_spans(prompt_token_ids, self.image_token_id):
            if image_index >= len(image_ids):
                raise RuntimeError("Gemma4Unified image span count mismatch")
            spans.append(
                {
                    "start_index": start,
                    "end_index": end - 1,
                    "identifier": image_ids[image_index],
                }
            )
            image_index += 1
        audio_index = 0
        for start, end in _token_spans(prompt_token_ids, self.audio_token_id):
            if audio_index >= len(audio_ids):
                raise RuntimeError("Gemma4Unified audio span count mismatch")
            spans.append(
                {
                    "start_index": start,
                    "end_index": end - 1,
                    "identifier": audio_ids[audio_index],
                }
            )
            audio_index += 1
        spans.sort(key=lambda span: span["start_index"])
        return spans
