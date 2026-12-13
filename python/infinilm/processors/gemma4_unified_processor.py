"""InfiniLM processor for gemma4_unified (S4-3).

Responsibilities (isomorphic to the mainline precedents
ernie4_5_vl_processor / minicpmv_processor):
  1) ``__call__``: hand the rendered prompt (with <|image|>/<|audio|>
     placeholders) plus media lists to the HF AutoProcessor
     (Gemma4UnifiedProcessor) to expand placeholders (boi+image*n+eoi /
     boa+audio*n+eoa), produce pixel_values / image_position_ids and extract
     640-samples-per-frame audio features; then run strict consistency checks
     (guarding against silent truncation from processor/template mismatch);
  2) ``build_model_inputs``: under static KV-cache scheduling, convert
     processed_inputs into the engine mm kwargs ``pixel_values`` /
     ``image_position_ids`` / ``visual_token_ranges`` / ``input_features`` /
     ``input_features_mask`` (contract identical to the S4-2 / S5 smoke tests
     and M12B acceptance):
       - pixel_values: per image [P, 6912] (P = num_soft_tokens upper bound,
         including tail padding rows whose positions are (-1,-1)); dtype =
         the dtype declared by the config (matching the engine weights);
       - image_position_ids: per image [P, 2] int64, padding rows clamped to 0
         (engine-side convention);
       - visual_token_ranges: flat [start, end) list of image_token runs;
       - input_features: per audio [rows, 640] of valid frames already
         stripped by the mask (S5 design D-2);
       - input_features_mask: per audio the full mask [T] int32 (used by the
         engine for the row-count check);
  3) ``apply_chat_template``: messages (image_url / audio_url content items)
     -> HF main-template rendering;
  4) ``get_mm_token_index_list``: image/audio placeholder runs <-> media
     identifier mapping.

References: transformers v5.10.0 ``processing_gemma4_unified.py``
(replace_image_token / replace_audio_token / mm_token_type_ids), E3
measurements (placeholder expansion and mm types), S4-2/S5 smoke tests and
M12B 12B acceptance (engine-side contract). Known limits: video is not
supported (ledger L7); static KV-cache scheduling only (paged is not
implemented, ledger L2; build_model_inputs raises explicitly for
SchedulerOutput).
"""

import torch
from transformers import AutoConfig, AutoProcessor
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _find_runs(token_ids, target_id):
    """Return the [start, end) list of contiguous runs of target_id."""
    runs = []
    start = None
    for index, token_id in enumerate(token_ids):
        if token_id == target_id:
            if start is None:
                start = index
        elif start is not None:
            runs.append((start, index))
            start = None
    if start is not None:
        runs.append((start, len(token_ids)))
    return runs


class Gemma4UnifiedProcessor(BasicLLMProcessor):
    def __init__(self, model_dir_path: str):
        self.processor = AutoProcessor.from_pretrained(
            model_dir_path, local_files_only=True
        )
        self.tokenizer = self.processor.tokenizer
        self.config = AutoConfig.from_pretrained(model_dir_path, local_files_only=True)

        def token_id(attr_name):
            value = getattr(self.tokenizer, attr_name, None)
            if value is not None:
                return int(value)
            value = getattr(self.config, attr_name, None)
            return int(value) if value is not None else None

        self.boi_token_id = token_id("boi_token_id")
        self.eoi_token_id = token_id("eoi_token_id")
        self.image_token_id = token_id("image_token_id")
        self.audio_token_id = token_id("audio_token_id")
        if self.image_token_id is None:
            raise ValueError(
                "gemma4_unified tokenizer/config is missing image_token_id"
            )

        dtype_name = getattr(self.config, "dtype", None) or getattr(
            self.config, "torch_dtype", None
        )
        self.placeholder_dtype = (
            getattr(torch, str(dtype_name).replace("torch.", ""))
            if dtype_name is not None
            else torch.float32
        )

    # ------------------------------------------------------------------ template

    @override
    def apply_chat_template(
        self,
        conversation,
        add_generation_prompt: bool = False,
        tokenize: bool = True,
        **kwargs,
    ):
        normalized = []
        has_media = False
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
                elif item_type == "image_url":
                    items.append({"type": "image"})
                    has_media = True
                elif item_type == "audio_url":
                    items.append({"type": "audio"})
                    has_media = True
                else:
                    raise NotImplementedError(
                        f"gemma4_unified chat template does not support content type: {item_type!r}"
                    )
            # Preserve message-level fields (tool_calls / reasoning / name /
            # tool_call_id ...): the real chat template renders them.
            normalized.append({**message, "content": items})
        if tokenize and has_media:
            raise NotImplementedError(
                "gemma4_unified: apply_chat_template with media only supports tokenize=False"
                " (placeholder expansion is done by processor.__call__)"
            )
        return self.processor.apply_chat_template(
            conversation=normalized,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    # ------------------------------------------------------------------ preprocessing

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
                "gemma4_unified: video input is not supported (known-limits ledger L7)"
            )
        if not images and not audios:
            return self.tokenizer(
                prompt,
                return_tensors=return_tensors,
                add_special_tokens=False,
                **kwargs,
            )
        if return_tensors not in (None, "pt"):
            raise ValueError(
                "gemma4_unified multimodal input only supports return_tensors='pt'"
            )

        try:
            comp = self.processor(
                text=[prompt],
                images=list(images) if images else None,
                audio=list(audios) if audios else None,
                return_tensors="pt",
                return_mm_token_type_ids=True,
                **kwargs,
            )
        except TypeError as exc:
            # Retry only when the processor rejects the explicit flag itself;
            # a TypeError raised inside the processor must propagate.
            if "return_mm_token_type_ids" not in str(exc):
                raise
            comp = self.processor(
                text=[prompt],
                images=list(images) if images else None,
                audio=list(audios) if audios else None,
                return_tensors="pt",
                **kwargs,
            )
        self._validate_and_annotate(comp)
        return comp

    def _validate_and_annotate(self, comp) -> None:
        """Strictly validate placeholder runs / features / masks against
        each other, then write the derived keys."""
        input_ids = comp["input_ids"]
        ids = input_ids[0].tolist() if input_ids.ndim == 2 else input_ids.tolist()
        token_types = comp.get("mm_token_type_ids")
        if token_types is None:
            raise RuntimeError(
                "gemma4_unified: HF processor did not return mm_token_type_ids"
                " (check return_mm_token_type_ids in text_kwargs)"
            )
        token_types = (
            token_types[0].tolist() if token_types.ndim == 2 else token_types.tolist()
        )

        image_runs = _find_runs(ids, self.image_token_id)
        audio_runs = (
            _find_runs(ids, self.audio_token_id)
            if self.audio_token_id is not None
            else []
        )

        pixel_values = comp.get("pixel_values")
        position_ids = comp.get("image_position_ids")
        num_images = 0 if pixel_values is None else int(pixel_values.shape[0])
        if len(image_runs) != num_images:
            raise RuntimeError(
                f"gemma4_unified: image placeholder run count ({len(image_runs)}) does not"
                f" match the image count ({num_images}) (check prompt placeholders"
                f" and the images argument)"
            )
        num_soft = comp.get("num_soft_tokens_per_image")
        for index, (start, end) in enumerate(image_runs):
            if num_soft is not None and int(num_soft[index]) != end - start:
                raise RuntimeError(
                    f"gemma4_unified: placeholder span {end - start} of image {index} != "
                    f"num_soft_tokens {int(num_soft[index])}"
                )
            if any(token_types[pos] != 1 for pos in range(start, end)):
                raise RuntimeError(
                    f"gemma4_unified: mm_token_type_ids of image placeholder run "
                    f"[{start},{end}) contains non-1 values"
                )
            if position_ids is not None:
                valid_rows = int((position_ids[index] != -1).all(dim=-1).sum().item())
                if valid_rows != end - start:
                    raise RuntimeError(
                        f"gemma4_unified: valid position rows {valid_rows} of image {index} "
                        f"!= placeholder span {end - start}"
                    )

        input_features = comp.get("input_features")
        input_features_mask = comp.get("input_features_mask")
        num_audios = 0 if input_features is None else int(input_features.shape[0])
        if len(audio_runs) != num_audios:
            raise RuntimeError(
                f"gemma4_unified: audio placeholder run count ({len(audio_runs)}) does not"
                f" match the audio count ({num_audios}) (check prompt placeholders"
                f" and the audios argument)"
            )
        if num_audios:
            if input_features_mask is None:
                raise RuntimeError("gemma4_unified: missing input_features_mask")
            for index, (start, end) in enumerate(audio_runs):
                frames = int(input_features_mask[index].sum().item())
                if frames != end - start:
                    raise RuntimeError(
                        f"gemma4_unified: valid frame count {frames} of audio {index} != "
                        f"placeholder span {end - start} (check the feature extractor"
                        f" and placeholder expansion)"
                    )
                if any(token_types[pos] != 3 for pos in range(start, end)):
                    raise RuntimeError(
                        f"gemma4_unified: mm_token_type_ids of audio placeholder run "
                        f"[{start},{end}) contains non-3 values"
                    )

        comp["visual_token_ranges"] = [
            int(value) for run in image_runs for value in run
        ]
        comp["audio_runs"] = [int(value) for run in audio_runs for value in run]

    # ------------------------------------------------------------------ engine inputs

    @override
    def build_model_inputs(
        self,
        scheduler_output,
        temperature: float = 1.0,
        top_p: float = 0.8,
        top_k: int = 1,
        **kwargs,
    ) -> dict:
        if isinstance(scheduler_output, StaticSchedulerOutput):
            model_inputs = self._build_model_input_from_static_scheduler_output(
                scheduler_output, temperature, top_p, top_k
            )
            self._append_gemma4_mm_inputs(model_inputs, scheduler_output)
            return model_inputs
        if isinstance(scheduler_output, SchedulerOutput):
            raise NotImplementedError(
                "gemma4_unified only supports static KV-cache scheduling"
                " (LLM(cache_type='static')); paged scheduling is not implemented (ledger L2)"
            )
        raise ValueError(
            "scheduler_output must be an instance of SchedulerOutput or "
            "StaticSchedulerOutput"
        )

    def _append_gemma4_mm_inputs(self, model_inputs: dict, scheduler_output) -> None:
        if not scheduler_output.is_prefill:
            # decode no longer needs mm kwargs (image/audio embeddings were
            # written into the KV cache during prefill).
            return
        requests = scheduler_output.scheduled_requests
        if len(requests) != 1:
            raise RuntimeError(
                "gemma4_unified static prefill supports a single request only (ledger L2)"
            )
        processed_inputs = requests[0].processed_inputs
        # A prefix-cache hit for a pure-text request is a legitimate fast path
        # (the reused KV prefix is text embeddings); only multimodal requests
        # must not hit the reuse (media embeddings are written at prefill;
        # skipping them would leave data missing). Rationale: the official
        # benchmark runs 1 warmup + 3 measured identical requests, so text
        # must support reuse.
        has_mm = bool(processed_inputs) and (
            processed_inputs.get("pixel_values") is not None
            or processed_inputs.get("input_features") is not None
        )
        if getattr(scheduler_output, "prefix_hit_len", 0) and has_mm:
            raise RuntimeError(
                "gemma4_unified multimodal prefill does not support a prefix-cache hit"
                " (has_multimodal_inputs requests should already be excluded from"
                " reuse by the static scheduler)"
            )
        if not processed_inputs:
            return

        from .. import _core as infinicore

        pixel_values = processed_inputs.get("pixel_values")
        if pixel_values is not None:
            position_ids = processed_inputs.get("image_position_ids")
            ranges = processed_inputs.get("visual_token_ranges")
            if position_ids is None or not ranges:
                raise RuntimeError(
                    "gemma4_unified: missing image_position_ids / visual_token_ranges"
                )
            model_inputs["pixel_values"] = [
                infinicore.from_torch(
                    pixel_values[index].to(self.placeholder_dtype).contiguous()
                )
                for index in range(pixel_values.shape[0])
            ]
            clamped = position_ids.to(torch.int64).clamp(min=0)
            model_inputs["image_position_ids"] = [
                infinicore.from_torch(clamped[index].contiguous())
                for index in range(clamped.shape[0])
            ]
            model_inputs["visual_token_ranges"] = [int(v) for v in ranges]

        input_features = processed_inputs.get("input_features")
        if input_features is not None:
            mask = processed_inputs.get("input_features_mask")
            if mask is None:
                raise RuntimeError("gemma4_unified: missing input_features_mask")
            mask = mask.bool()
            model_inputs["input_features"] = [
                infinicore.from_torch(
                    input_features[index][mask[index]]
                    .to(self.placeholder_dtype)
                    .contiguous()
                )
                for index in range(input_features.shape[0])
            ]
            model_inputs["input_features_mask"] = [
                infinicore.from_torch(mask[index].to(torch.int32).contiguous())
                for index in range(mask.shape[0])
            ]

    # ------------------------------------------------------------------ placeholder mapping

    @override
    def get_mm_token_index_list(
        self,
        prompt_token_ids,
        image_ids=None,
        video_ids=None,
        audio_ids=None,
        **kwargs,
    ):
        image_ids = list(image_ids or [])
        audio_ids = list(audio_ids or [])
        token_ids = [int(token_id) for token_id in prompt_token_ids]
        image_runs = _find_runs(token_ids, self.image_token_id)
        audio_runs = (
            _find_runs(token_ids, self.audio_token_id)
            if self.audio_token_id is not None
            else []
        )
        if len(image_runs) != len(image_ids):
            raise RuntimeError(
                f"gemma4_unified: image placeholder run count {len(image_runs)} != "
                f"image count {len(image_ids)}"
            )
        if len(audio_runs) != len(audio_ids):
            raise RuntimeError(
                f"gemma4_unified: audio placeholder run count {len(audio_runs)} != "
                f"audio count {len(audio_ids)}"
            )
        entries = []
        for (start, end), identifier in zip(image_runs, image_ids):
            entries.append(
                {
                    "start_index": start,
                    "end_index": end - 1,
                    "identifier": identifier,
                }
            )
        for (start, end), identifier in zip(audio_runs, audio_ids):
            entries.append(
                {
                    "start_index": start,
                    "end_index": end - 1,
                    "identifier": identifier,
                }
            )
        entries.sort(key=lambda entry: entry["start_index"])
        return entries
