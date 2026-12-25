import gc
import logging
import os
import time
from pathlib import Path

import torch
from transformers import AutoConfig, AutoProcessor
from transformers.dynamic_module_utils import get_class_from_dynamic_module
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor
from .sentencepiece_processor import SentencePieceProcessor

_IMAGE_PLACEHOLDER = "(<image>./</image>)"


class FM9GVProcessor(BasicLLMProcessor):
    """Processor for FM9G4B-V with Python-side vision encoding."""

    def __init__(self, model_dir_path: str):
        self.model_dir_path = model_dir_path
        self.config = AutoConfig.from_pretrained(model_dir_path, trust_remote_code=True)
        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, trust_remote_code=True
        )
        self.tokenizer = self.processor.tokenizer
        SentencePieceProcessor._fix_tokenizer_decode(self.tokenizer)

        self.query_num = int(self.config.query_num)
        self.hidden_size = int(self.config.hidden_size)
        self.vision_batch_size = int(getattr(self.config, "vision_batch_size", 16))
        self._vision_modules = None
        vision_device = os.environ.get("INFINILM_FM9GV_VISION_DEVICE", "cpu")
        if vision_device.split(":", 1)[0] == "npu":
            import torch_npu  # noqa: F401

        self.vision_device = torch.device(vision_device)
        if self.vision_device.type not in ("cpu", "npu"):
            raise ValueError("FM9GV vision device must be cpu or npu[:index]")

        if os.environ.get("INFINILM_FM9GV_PRELOAD_VISION", "0") == "1":
            started = time.perf_counter()
            self._load_vision_modules()
            warmup_image = os.environ.get("INFINILM_FM9GV_WARMUP_IMAGE")
            if warmup_image:
                from PIL import Image

                with Image.open(warmup_image) as source:
                    image = source.convert("RGB")
                prompt = self.apply_chat_template(
                    [
                        {
                            "role": "user",
                            "content": _IMAGE_PLACEHOLDER + "\nDescribe the image.",
                        }
                    ],
                    add_generation_prompt=True,
                    tokenize=False,
                )
                self(prompt, images=[image], return_tensors="pt")
            if self.vision_device.type == "npu":
                torch.npu.synchronize(self.vision_device)
            logging.getLogger(__name__).info(
                "FM9GV startup vision preparation completed in %.3fs (warmup_image=%s)",
                time.perf_counter() - started,
                warmup_image,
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
        if videos or audios:
            raise NotImplementedError("FM9G4B-V currently supports image input only")
        if not images:
            return self.tokenizer(
                prompt,
                return_tensors=return_tensors,
                add_special_tokens=False,
                **kwargs,
            )

        processed = self.processor(
            text=[prompt],
            images=[images],
            return_tensors="pt",
            **kwargs,
        )
        input_ids = torch.as_tensor(processed["input_ids"], dtype=torch.int64)
        context_limit = int(os.environ.get("INFINILM_SERVICE_MAX_CONTEXT", "0"))
        if context_limit and input_ids.numel() >= context_limit:
            raise ValueError(
                f"Image and conversation require {input_ids.numel()} input tokens; "
                f"context limit is {context_limit}. Clear the conversation or use a smaller image."
            )
        attention_mask = torch.ones_like(input_ids, dtype=torch.bool)
        image_bound = torch.as_tensor(
            processed["image_bound"][0], dtype=torch.int64
        ).reshape(-1, 2)
        vision_start = time.perf_counter()
        vision_embeddings = self._compute_vision_embeddings(
            processed["pixel_values"], processed["tgt_sizes"]
        )
        logging.getLogger(__name__).info(
            "FM9GV vision device=%s slices=%d input_tokens=%d elapsed=%.3fs",
            self.vision_device,
            vision_embeddings.shape[0],
            input_ids.numel(),
            time.perf_counter() - vision_start,
        )

        if image_bound.shape[0] != vision_embeddings.shape[0]:
            raise RuntimeError(
                "FM9G4B-V image slice count does not match image token spans"
            )
        for slice_idx, (start, end) in enumerate(image_bound.tolist()):
            if int(end) - int(start) != self.query_num:
                raise RuntimeError(
                    "FM9G4B-V image token span does not match query_num: "
                    f"[{start}, {end}) at slice {slice_idx}"
                )

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "pixel_values": vision_embeddings,
            "image_bound": image_bound,
        }

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized_conversation = []
        for message in conversation:
            content = message["content"]
            if not isinstance(content, list):
                normalized_conversation.append(message)
                continue

            content_items = []
            for item in content:
                item_type = item.get("type")
                if item_type == "text":
                    content_items.append(item.get("text", ""))
                elif item_type == "image_url":
                    content_items.append(_IMAGE_PLACEHOLDER)
                else:
                    raise NotImplementedError(
                        "FM9G4B-V chat content supports text and image_url only"
                    )
            normalized_conversation.append(
                {
                    "role": message["role"],
                    "content": "\n".join(content_items),
                }
            )

        return self.tokenizer.apply_chat_template(
            conversation=normalized_conversation,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @override
    def build_model_inputs(
        self,
        scheduler_output: SchedulerOutput | StaticSchedulerOutput,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        from .. import _core as infinicore

        model_inputs = super().build_model_inputs(
            scheduler_output, temperature, top_p, top_k, **kwargs
        )
        is_static = isinstance(scheduler_output, StaticSchedulerOutput)
        if is_static and not scheduler_output.is_prefill:
            return model_inputs

        has_image = any(
            request.processed_inputs is not None
            and "pixel_values" in request.processed_inputs
            for request in scheduler_output.scheduled_requests
        )
        if not has_image:
            return model_inputs
        if not is_static:
            raise NotImplementedError(
                "FM9G4B-V multimodal paged inference is not implemented yet"
            )

        request = scheduler_output.scheduled_requests[0]
        processed = request.processed_inputs
        if scheduler_output.prefix_hit_len != 0:
            raise RuntimeError(
                "FM9G4B-V image input cannot reuse a cached prompt prefix"
            )

        pixel_values = torch.as_tensor(processed["pixel_values"])
        image_bound = torch.as_tensor(processed["image_bound"], dtype=torch.int64)
        if pixel_values.ndim != 3:
            raise RuntimeError(
                "FM9G4B-V precomputed image embeddings must have shape "
                "[num_slices, query_num, hidden_size]"
            )
        if (
            pixel_values.shape[0] != image_bound.reshape(-1, 2).shape[0]
            or pixel_values.shape[1] != self.query_num
            or pixel_values.shape[2] != self.hidden_size
        ):
            raise RuntimeError(
                "FM9G4B-V image embedding shape does not match model configuration"
            )

        model_inputs["pixel_values"] = [infinicore.from_torch(pixel_values)]
        model_inputs["image_bound"] = [infinicore.from_torch(image_bound)]
        model_inputs["image_req_ids"] = [0]
        return model_inputs

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        image_ids = image_ids or []
        spans = []
        image_index = -1
        index = 0
        while index < len(prompt_token_ids):
            token_id = int(prompt_token_ids[index])
            if token_id == self.tokenizer.im_start_id:
                image_index += 1
            if token_id not in (
                self.tokenizer.im_start_id,
                self.tokenizer.slice_start_id,
            ):
                index += 1
                continue

            start = index + 1
            index += 1
            while index < len(prompt_token_ids):
                current_id = int(prompt_token_ids[index])
                if current_id in (
                    self.tokenizer.im_end_id,
                    self.tokenizer.slice_end_id,
                ):
                    break
                index += 1
            if index >= len(prompt_token_ids):
                raise RuntimeError("FM9G4B-V image token span is not closed")
            if image_index < 0 or image_index >= len(image_ids):
                raise RuntimeError("FM9G4B-V image token span count mismatch")
            spans.append(
                {
                    "start_index": start,
                    "end_index": index - 1,
                    "identifier": image_ids[image_index],
                }
            )
            index += 1

        if image_index + 1 != len(image_ids):
            raise RuntimeError("FM9G4B-V image token span count mismatch")
        return spans

    def _load_vision_modules(self):
        if self._vision_modules is not None:
            return self._vision_modules

        vision_cls = get_class_from_dynamic_module(
            "modeling_navit_siglip.SiglipVisionTransformer", self.model_dir_path
        )
        resampler_cls = get_class_from_dynamic_module(
            "resampler.Resampler", self.model_dir_path
        )

        vision_config = self.config.vision_config
        vision_config._attn_implementation = "eager"
        vpm = vision_cls(vision_config)
        if getattr(self.config, "drop_vision_last_layer", False):
            vpm.encoder.layers = vpm.encoder.layers[:-1]
        vpm.embed_dim = vpm.embeddings.embed_dim
        vpm.patch_size = vpm.embeddings.patch_size

        resampler = resampler_cls(
            num_queries=self.query_num,
            embed_dim=self.hidden_size,
            num_heads=vpm.embed_dim // 72,
            kv_dim=vpm.embed_dim,
            adaptive=True,
        )

        checkpoint = Path(self.model_dir_path) / "pytorch_model.bin"
        try:
            state_dict = torch.load(
                checkpoint,
                map_location="cpu",
                weights_only=True,
                mmap=True,
            )
        except TypeError:
            state_dict = torch.load(checkpoint, map_location="cpu", weights_only=True)
        vpm_state = {
            key[len("vpm.") :]: value
            for key, value in state_dict.items()
            if key.startswith("vpm.")
        }
        resampler_state = {
            key[len("resampler.") :]: value
            for key, value in state_dict.items()
            if key.startswith("resampler.")
        }
        del state_dict
        gc.collect()

        if not vpm_state or not resampler_state:
            raise RuntimeError("FM9G4B-V checkpoint does not contain vision weights")
        vpm.load_state_dict(vpm_state, strict=True)
        resampler.load_state_dict(resampler_state, strict=True)
        if self.vision_device.type == "npu":
            import torch_npu  # noqa: F401

            from .fm9gv_vision import FM9GVDeviceResampler

            if not torch.npu.is_available():
                raise RuntimeError("FM9GV NPU vision requested but NPU is unavailable")
            for name, parameter in list(vpm.named_parameters()) + list(
                resampler.named_parameters()
            ):
                if not torch.isfinite(parameter).all() or parameter.abs().max() > 65504:
                    raise RuntimeError(
                        f"FM9GV vision weight is unsafe for FP16: {name}"
                    )
            vpm.to(device=self.vision_device, dtype=torch.float16).eval()
            resampler.to(device=self.vision_device, dtype=torch.float16).eval()
            resampler = FM9GVDeviceResampler(resampler).eval()
        else:
            vpm.to(dtype=torch.float32).eval()
            resampler.to(dtype=torch.bfloat16).eval()

        self._vision_modules = (vpm, resampler)
        return self._vision_modules

    def _compute_vision_embeddings(self, pixel_values_list, tgt_sizes):
        if not pixel_values_list or not pixel_values_list[0]:
            raise RuntimeError("FM9G4B-V processor returned no image slices")

        all_pixel_values = []
        for image_values in pixel_values_list:
            if not image_values:
                raise RuntimeError("FM9G4B-V processor returned an empty image group")
            for slice_values in image_values:
                all_pixel_values.append(slice_values.flatten(end_dim=1).permute(1, 0))
        if isinstance(tgt_sizes, (list, tuple)):
            tgt_sizes = torch.cat(
                [
                    torch.as_tensor(image_sizes, dtype=torch.int32).reshape(-1, 2)
                    for image_sizes in tgt_sizes
                ],
                dim=0,
            )
        else:
            tgt_sizes = torch.as_tensor(tgt_sizes, dtype=torch.int32).reshape(-1, 2)
        if tgt_sizes.shape[0] != len(all_pixel_values):
            raise RuntimeError("FM9G4B-V image slice and target size count mismatch")

        max_patches = int((tgt_sizes[:, 0] * tgt_sizes[:, 1]).max().item())
        padded_pixels = torch.nn.utils.rnn.pad_sequence(
            all_pixel_values, batch_first=True, padding_value=0.0
        )
        batch_size, padded_patch_length, channels = padded_pixels.shape
        if channels % 3 != 0:
            raise RuntimeError(
                "FM9G4B-V image slice channel dimension must be divisible by three"
            )
        all_pixels = (
            padded_pixels.permute(0, 2, 1)
            .reshape(batch_size, 3, -1, padded_patch_length)
            .to(torch.float32)
        )
        patch_attention_mask = torch.zeros(
            (batch_size, 1, max_patches), dtype=torch.bool
        )
        for slice_idx, target_size in enumerate(tgt_sizes):
            patch_count = int(target_size[0].item()) * int(target_size[1].item())
            patch_attention_mask[slice_idx, 0, :patch_count] = True

        vpm, resampler = self._load_vision_modules()
        all_pixels = all_pixels.to(
            device=self.vision_device, dtype=next(vpm.parameters()).dtype
        )
        patch_attention_mask = patch_attention_mask.to(self.vision_device)
        with torch.inference_mode():
            hidden_states = []
            for start in range(0, batch_size, self.vision_batch_size):
                end = min(start + self.vision_batch_size, batch_size)
                hidden_states.append(
                    vpm(
                        all_pixels[start:end],
                        patch_attention_mask=patch_attention_mask[start:end],
                        tgt_sizes=tgt_sizes[start:end],
                    ).last_hidden_state
                )
            vision_embedding = resampler(torch.cat(hidden_states, dim=0), tgt_sizes)

        if vision_embedding.shape != (
            batch_size,
            self.query_num,
            self.hidden_size,
        ):
            raise RuntimeError(
                "FM9G4B-V vision output shape "
                f"{tuple(vision_embedding.shape)} does not match "
                f"({batch_size}, {self.query_num}, {self.hidden_size})"
            )
        if not torch.isfinite(vision_embedding.float()).all():
            raise RuntimeError("FM9G4B-V vision output contains NaN or infinity")

        result = vision_embedding.to(torch.float16)
        if not torch.isfinite(result.float()).all():
            raise RuntimeError("FM9G4B-V vision output overflows after FP16 conversion")
        # InfiniCore.from_torch currently accepts CPU/CUDA tensors only.
        return result.cpu()
