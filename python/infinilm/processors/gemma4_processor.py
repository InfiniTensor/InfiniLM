"""Prepare Gemma 4 chat tokens, image patches and log-mel audio features."""

import json
from pathlib import Path

import numpy as np

from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _media_spans(token_ids, token_id):
    mask = np.asarray(token_ids) == token_id
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return [(int(start), int(end)) for start, end in edges.reshape(-1, 2)]


class Gemma4Processor(BasicLLMProcessor):
    supports_audio_chat = True

    def __init__(self, model_dir_path: str):
        config = json.loads(
            (Path(model_dir_path) / "config.json").read_text(encoding="utf-8")
        )
        self.hf_processor = None
        vision = config.get("vision_config")
        self.has_audio = config.get("audio_config") is not None
        self.image_token_id = config.get("image_token_id")
        self.audio_token_id = config.get("audio_token_id")
        if vision is not None:
            self.patches_per_token = vision["pooling_kernel_size"] ** 2
        if vision is None and not self.has_audio:
            super().__init__(model_dir_path)
            return

        from transformers import AutoProcessor

        self.hf_processor = AutoProcessor.from_pretrained(model_dir_path)
        self.tokenizer = self.hf_processor.tokenizer

    def apply_chat_template(self, conversation, **kwargs):
        messages = self._normalize_messages(conversation)
        if self.hf_processor is None:
            return super().apply_chat_template(conversation, **kwargs)
        return self.hf_processor.apply_chat_template(messages, **kwargs)

    def _normalize_messages(self, conversation, images=None):
        messages = []
        for message in conversation:
            content = message["content"]
            if isinstance(content, str):
                content = [{"type": "text", "text": content}]
            elif not isinstance(content, list):
                messages.append(message)
                continue
            items = []
            for item in content:
                if item.get("type") == "image_url":
                    item = (
                        {"type": "image", "image": next(images)}
                        if images is not None
                        else {"type": "image", "url": item["image_url"]["url"]}
                    )
                elif item.get("type") in ("audio", "audio_url"):
                    self._require_audio()
                    if item["type"] == "audio_url":
                        item = {"type": "audio", "path": item["audio_url"]["url"]}
                items.append(item)
            messages.append({**message, "content": items})
        return messages

    def _require_audio(self):
        if not self.has_audio:
            raise ValueError("This Gemma 4 checkpoint has no audio_config")

    def encode_multimodal_chat_inputs(
        self, conversation, *, images, videos, audios, **kwargs
    ):
        self._validate_media(images, videos, audios)
        if images:
            from PIL import ImageOps

            images_iter = iter(ImageOps.exif_transpose(image) for image in images)
        else:
            images_iter = None
        messages = self._normalize_messages(conversation, images_iter)
        inputs = self.hf_processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, **kwargs
        )
        return self._pack_media(inputs, len(images), len(audios))

    def _validate_media(self, images, videos, audios):
        if audios:
            self._require_audio()
        if videos:
            raise ValueError("Gemma 4 video inputs are not supported")
        if images and not hasattr(self, "patches_per_token"):
            raise ValueError("This Gemma 4 checkpoint has no vision configuration")

    def __call__(
        self,
        prompt,
        images=None,
        videos=None,
        audios=None,
        return_tensors=None,
        **kwargs,
    ):
        self._validate_media(images, videos, audios)
        if not images and not audios:
            return super().__call__(prompt, return_tensors=return_tensors, **kwargs)

        inputs = self.hf_processor(
            text=prompt,
            images=[images] if images else None,
            audio=audios,
            add_special_tokens=False,
            return_tensors=return_tensors or "np",
            **kwargs,
        )
        return self._pack_media(inputs, len(images or ()), len(audios or ()))

    def _pack_media(self, inputs, image_count, audio_count):
        packed = {
            "input_ids": inputs["input_ids"],
            "requires_full_prefill": True,
        }
        if image_count:
            packed.update(self._pack_images(inputs, image_count))
        if audio_count:
            packed.update(self._pack_audio(inputs, audio_count))
        return packed

    def _pack_images(self, inputs, image_count):
        spans = _media_spans(np.asarray(inputs["input_ids"])[0], self.image_token_id)
        if len(spans) != image_count:
            raise ValueError("Gemma 4 requires one image token span per image")

        pixels, positions = [], []
        for image_patches, image_positions, (start, end) in zip(
            inputs["pixel_values"], inputs["image_position_ids"], spans, strict=True
        ):
            coords = np.asarray(image_positions, dtype=np.int64)
            valid = (coords >= 0).all(axis=-1)
            if int(valid.sum()) != (end - start) * self.patches_per_token:
                raise ValueError(
                    "Gemma 4 image patch count differs from its token span"
                )
            pixels.append(np.asarray(image_patches, dtype=np.float32)[valid])
            positions.append(coords[valid])
        return {
            "pixel_values": pixels,
            "tgt_sizes": positions,
            "image_bound": spans,
        }

    def _pack_audio(self, inputs, audio_count):
        spans = _media_spans(np.asarray(inputs["input_ids"])[0], self.audio_token_id)
        if len(spans) != audio_count:
            raise ValueError("Gemma 4 requires one nonempty audio token span per clip")
        features = []
        for clip, mask, (start, end) in zip(
            inputs["input_features"], inputs["input_features_mask"], spans, strict=True
        ):
            mask = np.asarray(mask, dtype=bool)
            clip = np.asarray(clip, dtype=np.float32)
            if clip.ndim != 2 or mask.shape != (clip.shape[0],):
                raise ValueError("Gemma 4 audio requires a frame mask for each clip")
            frames = int(mask.sum())
            if (
                not frames
                or not mask[:frames].all()
                or (frames + 3) // 4 != end - start
            ):
                raise ValueError(
                    "Gemma 4 audio frame mask does not match its token span"
                )
            # Each HF convolution masks its input before applying stride 2 and
            # zero padding. Trailing masked frames can therefore be dropped.
            features.append(np.ascontiguousarray(clip[:frames]))
        return {"audio_features": features, "audio_bound": spans}

    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        mappings = []
        for token_id, media_ids in (
            (self.image_token_id, image_ids),
            (self.audio_token_id, audio_ids),
        ):
            if media_ids:
                spans = _media_spans(prompt_token_ids, token_id)
                mappings.extend(
                    {"start_index": start, "identifier": media_id}
                    for (start, _), media_id in zip(spans, media_ids, strict=True)
                )
        return sorted(mappings, key=lambda mapping: mapping["start_index"])

    def build_model_inputs(self, scheduler_output, *args, **kwargs):
        model_inputs = super().build_model_inputs(scheduler_output, *args, **kwargs)
        if not isinstance(scheduler_output, StaticSchedulerOutput):
            return model_inputs
        if not scheduler_output.is_prefill:
            return model_inputs

        processed = scheduler_output.scheduled_requests[0].processed_inputs or {}
        if "pixel_values" not in processed and "audio_features" not in processed:
            return model_inputs
        from .. import _core as infinicore

        if "pixel_values" in processed:
            model_inputs.update(
                pixel_values=[
                    infinicore.from_numpy(image) for image in processed["pixel_values"]
                ],
                tgt_sizes=[
                    infinicore.from_numpy(coords) for coords in processed["tgt_sizes"]
                ],
                image_bound=[
                    infinicore.from_list([[start, end]], dtype=infinicore.int64)
                    for start, end in processed["image_bound"]
                ],
                image_req_ids=[0] * len(processed["pixel_values"]),
            )
        if "audio_features" in processed:
            model_inputs.update(
                audio_features=[
                    infinicore.from_numpy(clip) for clip in processed["audio_features"]
                ],
                audio_positions=[
                    (0, start, end) for start, end in processed["audio_bound"]
                ],
            )
        return model_inputs
