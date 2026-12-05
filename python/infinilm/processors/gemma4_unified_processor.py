import json
import math
from pathlib import Path

from typing_extensions import override

from .basic_llm_processor import BasicLLMProcessor


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    """Gemma4-Unified processor for text, image+text and audio+text inference.

    The checkpoint ships its chat template as a standalone
    ``chat_template.jinja`` file rather than embedding it in
    ``tokenizer_config.json``. Both media paths are encoder-free: raw 16x16
    image patches are merged 3x3 into 48x48 model patches, and raw 16 kHz
    audio is chunked into 640-sample waveform frames. The language model
    projects them directly; no independent vision/audio tower is involved.
    """

    def __init__(self, model_dir_path: str):
        from transformers import AutoTokenizer
        from transformers import __version__ as transformers_version

        # transformers 5 stores ``extra_special_tokens`` as a list, while
        # transformers 4 expects a name -> token mapping. Normalize the config
        # at load time so the released checkpoint works with either version
        # without modifying shared processor code or the checkpoint itself.
        tokenizer_kwargs = {"trust_remote_code": True}
        if int(transformers_version.split(".", 1)[0]) < 5:
            config_path = Path(model_dir_path) / "tokenizer_config.json"
            if config_path.is_file():
                tokenizer_config = json.loads(config_path.read_text(encoding="utf-8"))
                extra_special_tokens = tokenizer_config.get("extra_special_tokens")
                if isinstance(extra_special_tokens, list):
                    tokenizer_kwargs["extra_special_tokens"] = {
                        token: token for token in extra_special_tokens
                    }
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_dir_path, **tokenizer_kwargs
        )

        template_path = Path(model_dir_path) / "chat_template.jinja"
        self._chat_template = (
            template_path.read_text(encoding="utf-8")
            if template_path.is_file()
            else None
        )

        config_path = Path(model_dir_path) / "config.json"
        self._config = json.loads(config_path.read_text(encoding="utf-8"))
        vision_config = self._config.get("vision_config") or {}
        self._vision_config = vision_config if vision_config else None
        self._patch_size = int(vision_config.get("patch_size", 16))
        self._model_patch_size = int(vision_config.get("model_patch_size", 48))
        self._pooling_kernel_size = int(vision_config.get("pooling_kernel_size", 3))
        self._max_soft_tokens = int(vision_config.get("num_soft_tokens", 280))
        self._image_token_id = int(self._config.get("image_token_id", 258880))
        self._boi_token = getattr(self.tokenizer, "boi_token", "<|image>")
        self._eoi_token = getattr(self.tokenizer, "eoi_token", "<image|>")
        self._image_token = getattr(self.tokenizer, "image_token", "<|image|>")

        audio_config = self._config.get("audio_config") or {}
        self._audio_config = audio_config if audio_config else None
        processor_config_path = Path(model_dir_path) / "processor_config.json"
        processor_config = (
            json.loads(processor_config_path.read_text(encoding="utf-8"))
            if processor_config_path.is_file()
            else {}
        )
        feature_extractor = processor_config.get("feature_extractor") or {}
        self._audio_sampling_rate = int(feature_extractor.get("sampling_rate", 16000))
        self._audio_samples_per_token = int(
            feature_extractor.get(
                "audio_samples_per_token",
                audio_config.get("audio_samples_per_token", 640),
            )
        )
        self._audio_feature_size = int(
            feature_extractor.get(
                "feature_size", audio_config.get("audio_embed_dim", 640)
            )
        )
        if self._audio_samples_per_token <= 0 or self._audio_feature_size <= 0:
            raise ValueError("Gemma4 audio processor config is invalid")
        self._audio_token_id = int(self._config.get("audio_token_id", 258881))
        self._boa_token_id = int(self._config.get("boa_token_id", 256000))
        self._eoa_token_id = int(
            self._config.get(
                "eoa_token_index", self._config.get("eoa_token_id", 258883)
            )
        )
        self._audio_token = getattr(self.tokenizer, "audio_token", None) or "<|audio|>"
        self._boa_token = getattr(self.tokenizer, "boa_token", None) or "<|audio>"
        self._eoa_token = getattr(self.tokenizer, "eoa_token", None) or "<audio|>"
        if self._audio_config is not None:
            output_proj_dims = int(
                audio_config.get("output_proj_dims", self._audio_feature_size)
            )
            if output_proj_dims != self._audio_feature_size:
                raise ValueError(
                    "Gemma4 audio feature_size does not match output_proj_dims"
                )

    @staticmethod
    def _aspect_ratio_preserving_size(
        height: int,
        width: int,
        patch_size: int,
        max_patches: int,
        pooling_kernel_size: int,
    ) -> tuple[int, int]:
        total_px = height * width
        target_px = max_patches * (patch_size**2)
        factor = math.sqrt(target_px / total_px)
        side_mult = pooling_kernel_size * patch_size
        target_height = int(math.floor(factor * height / side_mult)) * side_mult
        target_width = int(math.floor(factor * width / side_mult)) * side_mult
        if target_height == 0 and target_width == 0:
            raise ValueError("Gemma4 image resize produced a 0x0 image")
        max_side_length = (max_patches // pooling_kernel_size**2) * side_mult
        if target_height == 0:
            target_height = side_mult
            target_width = min(
                int(math.floor(width / height)) * side_mult, max_side_length
            )
        elif target_width == 0:
            target_width = side_mult
            target_height = min(
                int(math.floor(height / width)) * side_mult, max_side_length
            )
        if target_height * target_width > target_px:
            raise ValueError(
                f"Gemma4 image resize exceeds {max_patches} patches: "
                f"{target_height}x{target_width}"
            )
        return target_height, target_width

    @staticmethod
    def _convert_image_to_patches(image, patch_size: int):
        channels, height, width = image.shape
        patch_height = height // patch_size
        patch_width = width // patch_size
        patches = image.reshape(
            channels, patch_height, patch_size, patch_width, patch_size
        )
        patches = patches.permute(1, 3, 2, 4, 0)
        return patches.reshape(patch_height * patch_width, -1)

    @staticmethod
    def _patches_merge(patches, positions_xy, length: int):
        patch_size = math.isqrt(patches.shape[-1] // 3)
        if patches.shape[-1] != patch_size * patch_size * 3:
            raise ValueError("Gemma4 patch dimension is invalid")
        k = math.isqrt(patches.shape[-2] // length)
        if k * k * length != patches.shape[-2]:
            raise ValueError("Gemma4 patch merge length is invalid")
        max_x = positions_xy[..., 0].max(dim=-1, keepdim=True)[0] + 1
        kernel_idxs = positions_xy.div(k, rounding_mode="floor")
        num_from_top_left = (
            k * k * kernel_idxs[..., 0] + k * max_x * kernel_idxs[..., 1]
        )
        within = positions_xy.remainder(k)
        target_ordering = within[..., 0] + within[..., 1] * k + num_from_top_left
        perm = target_ordering.long().argsort(dim=-1)
        permuted_patches = patches.gather(-2, perm.unsqueeze(-1).expand_as(patches))
        batch_shape = patches.shape[:-2]
        merged = permuted_patches.reshape(
            *batch_shape, length, k, k, patch_size, patch_size, 3
        )
        merged = merged.permute(*range(len(batch_shape)), -6, -5, -3, -4, -2, -1)
        merged = merged.reshape(
            *batch_shape, length, k * patch_size * k * patch_size * 3
        )
        permuted_positions = positions_xy.float().gather(
            -2, perm.unsqueeze(-1).expand_as(positions_xy)
        )
        padding = (positions_xy == -1).all(dim=-1, keepdim=True)
        permuted_positions = (
            permuted_positions * (~padding).float()
            + positions_xy.float() * padding.float()
        )
        permuted_positions = permuted_positions.reshape(*batch_shape, length, k * k, 2)
        merged_positions = permuted_positions.div(k, rounding_mode="floor")
        merged_positions = merged_positions.min(dim=-2)[0].long()
        return merged, merged_positions

    def _preprocess_image(self, image):
        import numpy as np
        import torch
        from torchvision.transforms import InterpolationMode
        from torchvision.transforms.v2 import functional as tvF

        if self._vision_config is None:
            raise RuntimeError("Gemma4 checkpoint has no vision_config")

        device = (
            torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")
        )
        array = np.array(image.convert("RGB"))
        pixels = torch.from_numpy(array).permute(2, 0, 1).to(device)
        max_patches = self._max_soft_tokens * self._pooling_kernel_size**2
        target_h, target_w = self._aspect_ratio_preserving_size(
            height=pixels.shape[1],
            width=pixels.shape[2],
            patch_size=self._patch_size,
            max_patches=max_patches,
            pooling_kernel_size=self._pooling_kernel_size,
        )
        # HuggingFace resizes the uint8 image before rescaling. Doing the
        # bicubic resize after /255 changes the result measurably.
        pixels = tvF.resize(
            pixels,
            [target_h, target_w],
            interpolation=InterpolationMode.BICUBIC,
            antialias=True,
        ).float()
        pixels = pixels / 255.0
        patches = self._convert_image_to_patches(pixels, self._patch_size)
        patch_h = target_h // self._patch_size
        patch_w = target_w // self._patch_size
        grid_x, grid_y = torch.meshgrid(
            torch.arange(patch_w, device=device),
            torch.arange(patch_h, device=device),
            indexing="xy",
        )
        positions = torch.stack([grid_x, grid_y], dim=-1).reshape(patches.shape[0], 2)
        num_soft_tokens = patches.shape[0] // self._pooling_kernel_size**2
        merged, merged_positions = self._patches_merge(
            patches.unsqueeze(0), positions.unsqueeze(0), num_soft_tokens
        )
        return (
            merged.squeeze(0).to(torch.bfloat16).cpu(),
            merged_positions.squeeze(0).to(torch.int64).cpu(),
            num_soft_tokens,
        )

    def _preprocess_audio(self, audio):
        import numpy as np
        import torch

        if self._audio_config is None:
            raise RuntimeError("Gemma4 checkpoint has no audio_config")

        if isinstance(audio, (str, Path)):
            import librosa

            waveform, _ = librosa.load(
                str(audio), sr=self._audio_sampling_rate, mono=True
            )
        elif isinstance(audio, bytes):
            import io

            import librosa

            waveform, _ = librosa.load(
                io.BytesIO(audio), sr=self._audio_sampling_rate, mono=True
            )
        elif isinstance(audio, np.ndarray):
            waveform = audio
        elif torch.is_tensor(audio):
            waveform = audio.detach().cpu().numpy()
        else:
            raise TypeError(
                "Gemma4 audio input must be a path, bytes, numpy array or tensor"
            )

        waveform = np.asarray(waveform, dtype=np.float32).reshape(-1)
        if waveform.size == 0:
            raise ValueError("Gemma4 audio input is empty")
        pad = (-waveform.size) % self._audio_samples_per_token
        if pad:
            waveform = np.pad(waveform, (0, pad))
        num_soft_tokens = waveform.size // self._audio_samples_per_token
        frames = torch.from_numpy(
            waveform.reshape(num_soft_tokens, self._audio_samples_per_token)
        )
        # HuggingFace extracts float32 features and casts to the model dtype
        # inside the multimodal embedder.
        return frames.to(torch.bfloat16).cpu(), num_soft_tokens

    @staticmethod
    def _find_token_runs(token_ids, token_id):
        runs = []
        index = 0
        while index < len(token_ids):
            if token_ids[index] != token_id:
                index += 1
                continue
            start = index
            while index < len(token_ids) and token_ids[index] == token_id:
                index += 1
            runs.append((start, index))
        return runs

    def _expand_media_placeholders(self, prompt, image_counts, audio_counts):
        import re

        pattern = re.compile(
            f"({re.escape(self._image_token)}|{re.escape(self._audio_token)})"
        )
        parts = pattern.split(prompt)
        expanded = [parts[0]]
        image_index = 0
        audio_index = 0
        for index in range(1, len(parts), 2):
            placeholder = parts[index]
            text = parts[index + 1]
            if placeholder == self._image_token:
                if image_index >= len(image_counts):
                    raise ValueError(
                        "Gemma4 image placeholders exceed the number of images"
                    )
                expanded.append(
                    self._boi_token
                    + self._image_token * image_counts[image_index]
                    + self._eoi_token
                )
                image_index += 1
            elif placeholder == self._audio_token:
                if audio_index >= len(audio_counts):
                    raise ValueError(
                        "Gemma4 audio placeholders exceed the number of audios"
                    )
                expanded.append(
                    self._boa_token
                    + self._audio_token * audio_counts[audio_index]
                    + self._eoa_token
                )
                audio_index += 1
            else:
                raise ValueError("Gemma4 media placeholder is unsupported")
            expanded.append(text)
        if image_index != len(image_counts) or audio_index != len(audio_counts):
            raise ValueError(
                "Gemma4 media placeholders do not match the preprocessed inputs"
            )
        return "".join(expanded)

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
                "Gemma4-Unified processor currently supports text, image and audio"
            )
        images = list(images) if images else []
        audios = list(audios) if audios else []
        if not images and not audios:
            return self.tokenizer(
                prompt, add_special_tokens=False, return_tensors=return_tensors
            )

        import torch

        if images and self._vision_config is None:
            raise RuntimeError("Gemma4 checkpoint has no vision_config")
        if audios and self._audio_config is None:
            raise RuntimeError("Gemma4 checkpoint has no audio_config")
        if prompt.count(self._image_token) != len(images):
            raise ValueError(
                "Gemma4 image placeholders do not match the number of images"
            )
        if prompt.count(self._audio_token) != len(audios):
            raise ValueError(
                "Gemma4 audio placeholders do not match the number of audios"
            )

        pixel_values = []
        tgt_sizes = []
        image_counts = []
        for image in images:
            patches, positions, count = self._preprocess_image(image)
            pixel_values.append(patches)
            tgt_sizes.append(positions)
            image_counts.append(count)

        input_features = []
        audio_counts = []
        for audio in audios:
            features, count = self._preprocess_audio(audio)
            input_features.append(features)
            audio_counts.append(count)

        expanded = self._expand_media_placeholders(prompt, image_counts, audio_counts)
        encoded = self.tokenizer(
            expanded,
            add_special_tokens=False,
            return_tensors=return_tensors or "pt",
        )
        input_ids = encoded["input_ids"]
        token_ids = input_ids[0].tolist() if input_ids.ndim == 2 else input_ids.tolist()

        image_runs = self._find_token_runs(token_ids, self._image_token_id)
        audio_runs = self._find_token_runs(token_ids, self._audio_token_id)
        if len(image_runs) != len(image_counts) or any(
            end - start != count
            for (start, end), count in zip(image_runs, image_counts)
        ):
            raise ValueError(
                "Gemma4 image token spans do not match the preprocessed images"
            )
        if len(audio_runs) != len(audio_counts) or any(
            end - start != count
            for (start, end), count in zip(audio_runs, audio_counts)
        ):
            raise ValueError(
                "Gemma4 audio token spans do not match the preprocessed audios"
            )

        result = dict(encoded)
        if images:
            result["pixel_values"] = pixel_values
            result["tgt_sizes"] = tgt_sizes
            result["image_bound"] = torch.tensor(image_runs, dtype=torch.int64)
            result["visual_token_ranges"] = [
                value for start, end in image_runs for value in (start, end)
            ]
        if audios:
            result["input_features"] = input_features
            result["audio_bound"] = torch.tensor(audio_runs, dtype=torch.int64)
            result["audio_token_ranges"] = [
                value for start, end in audio_runs for value in (start, end)
            ]
        return result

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
                elif item_type in ("image", "image_url"):
                    items.append({"type": "image"})
                elif item_type in ("audio", "audio_url", "input_audio"):
                    items.append({"type": "audio"})
                else:
                    raise NotImplementedError(
                        f"Unsupported Gemma4 content type: {item_type}"
                    )
            normalized.append({**message, "content": items})

        if self._chat_template is not None:
            kwargs.setdefault("chat_template", self._chat_template)
        # Gemma4's canonical text template branches on enable_thinking. The
        # text-only evaluation path uses the non-thinking response framing.
        kwargs.setdefault("enable_thinking", False)
        return self.tokenizer.apply_chat_template(
            conversation=normalized,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    @override
    def build_model_inputs(
        self,
        scheduler_output,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        from ..llm.scheduler import SchedulerOutput
        from ..llm.static_scheduler import StaticSchedulerOutput

        if isinstance(scheduler_output, StaticSchedulerOutput):
            model_inputs = self._build_model_input_from_static_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
            self._append_static_image_inputs(model_inputs, scheduler_output)
            self._append_static_audio_inputs(model_inputs, scheduler_output)
            return model_inputs
        if isinstance(scheduler_output, SchedulerOutput):
            if any(
                req.processed_inputs
                and (
                    req.processed_inputs.get("pixel_values")
                    or req.processed_inputs.get("input_features")
                )
                for req in scheduler_output.scheduled_requests
            ):
                raise NotImplementedError(
                    "Gemma4 media input currently supports the static cache path"
                )
            return self._build_model_input_from_batch_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
        raise ValueError(
            "scheduler_output must be an instance of SchedulerOutput or "
            "StaticSchedulerOutput"
        )

    def _append_static_image_inputs(self, model_inputs, scheduler_output):
        if not scheduler_output.is_prefill:
            return
        if scheduler_output.num_requests != 1:
            raise NotImplementedError(
                "Gemma4 image input currently supports batch size 1"
            )
        request = scheduler_output.scheduled_requests[0]
        processed = request.processed_inputs
        if not processed or not processed.get("pixel_values"):
            return
        if scheduler_output.prefix_hit_len:
            raise NotImplementedError(
                "Gemma4 image prefill does not support prefix cache reuse yet"
            )

        from .. import _core as infinicore

        pixel_values = processed["pixel_values"]
        tgt_sizes = processed.get("tgt_sizes")
        ranges = processed.get("visual_token_ranges")
        if tgt_sizes is None or len(tgt_sizes) != len(pixel_values):
            raise RuntimeError(
                "Gemma4 image input requires one tgt_sizes entry per image"
            )
        if ranges is None:
            raise RuntimeError("Gemma4 image input requires visual_token_ranges")

        model_inputs["pixel_values"] = [
            infinicore.from_torch(tensor.contiguous()) for tensor in pixel_values
        ]
        model_inputs["tgt_sizes"] = [
            infinicore.from_torch(tensor.contiguous()) for tensor in tgt_sizes
        ]
        model_inputs["visual_token_ranges"] = list(ranges)

    def _append_static_audio_inputs(self, model_inputs, scheduler_output):
        if not scheduler_output.is_prefill:
            return
        if scheduler_output.num_requests != 1:
            raise NotImplementedError(
                "Gemma4 audio input currently supports batch size 1"
            )
        request = scheduler_output.scheduled_requests[0]
        processed = request.processed_inputs
        if not processed or not processed.get("input_features"):
            return
        if scheduler_output.prefix_hit_len:
            raise NotImplementedError(
                "Gemma4 audio prefill does not support prefix cache reuse yet"
            )

        from .. import _core as infinicore

        input_features = processed["input_features"]
        ranges = processed.get("audio_token_ranges")
        if ranges is None:
            raise RuntimeError("Gemma4 audio input requires audio_token_ranges")
        if len(ranges) != 2 * len(input_features):
            raise RuntimeError(
                "Gemma4 audio input requires one audio_token_ranges entry per audio"
            )

        model_inputs["input_features"] = [
            infinicore.from_torch(tensor.contiguous()) for tensor in input_features
        ]
        model_inputs["audio_token_ranges"] = list(ranges)

    @override
    def get_mm_token_index_list(
        self, prompt_token_ids, image_ids=None, video_ids=None, audio_ids=None, **kwargs
    ):
        image_ids = image_ids or []
        audio_ids = audio_ids or []
        result = []
        image_index = 0
        audio_index = 0
        index = 0
        while index < len(prompt_token_ids):
            token_id = prompt_token_ids[index]
            if token_id not in (self._image_token_id, self._audio_token_id):
                index += 1
                continue
            start = index
            while index < len(prompt_token_ids) and prompt_token_ids[index] == token_id:
                index += 1
            if token_id == self._image_token_id:
                if image_index >= len(image_ids):
                    raise RuntimeError("Gemma4 image token spans exceed image inputs")
                identifier = image_ids[image_index]
                image_index += 1
            else:
                if audio_index >= len(audio_ids):
                    raise RuntimeError("Gemma4 audio token spans exceed audio inputs")
                identifier = audio_ids[audio_index]
                audio_index += 1
            result.append(
                {
                    "start_index": start,
                    "end_index": index - 1,
                    "identifier": identifier,
                }
            )
        if image_index != len(image_ids):
            raise RuntimeError("Gemma4 image token spans do not match image inputs")
        if audio_index != len(audio_ids):
            raise RuntimeError("Gemma4 audio token spans do not match audio inputs")
        return result
