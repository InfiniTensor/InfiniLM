"""gemma4_unified 的 InfiniLM 处理器（S4-3）。

职责（与 main 主线先例 ernie4_5_vl_processor / minicpmv_processor 同构）：
  1) ``__call__``：把已渲染 prompt（含 <|image|>/<|audio|> 占位符）+ 媒体列表交给 HF
     AutoProcessor（Gemma4UnifiedProcessor），完成占位符展开（boi+image×n+eoi /
     boa+audio×n+eoa）、pixel_values / image_position_ids 生成、音频 640 采样/帧特征提取；
     并做严格一致性校验（防处理器/模板错配导致的静默截断）；
  2) ``build_model_inputs``：静态 KV cache 调度下，把 processed_inputs 转成引擎 mm kwargs
     ``pixel_values`` / ``image_position_ids`` / ``visual_token_ranges`` /
     ``input_features`` / ``input_features_mask``（契约与 S4-2 / S5 冒烟、M12B 验收一致）：
       - pixel_values：每图 [P, 6912]（P = num_soft_tokens 上限，含尾部 padding 行，
         padding 行位置为 (-1,-1)）；dtype = config 声明 dtype（与引擎权重一致）；
       - image_position_ids：每图 [P, 2] int64，padding 行 clamp 到 0（引擎侧约定）；
       - visual_token_ranges：image_token 连续 run 的 [start, end) 平坦列表；
       - input_features：每条音频 [rows, 640] **已按 mask 剥离的有效帧**（S5 方案 D-2）；
       - input_features_mask：每条音频完整 mask [T] int32（引擎侧行数校验用）；
  3) ``apply_chat_template``：messages（image_url / audio_url 内容项）→ HF 主模板渲染；
  4) ``get_mm_token_index_list``：image/audio 占位 run ↔ 媒体 identifier 映射。

依据：transformers v5.10.0 ``processing_gemma4_unified.py``（replace_image_token /
replace_audio_token / mm_token_type_ids）、E3 实测（占位展开与 mm 类型）、S4-2/S5 冒烟与
M12B 12B 验收（引擎侧契约）。已知限制：video 不支持（台账 L7）；仅静态 KV cache 调度
（paged 未实现，台账 L2；build_model_inputs 对 SchedulerOutput 显式报错）。
"""

import torch
from transformers import AutoConfig, AutoProcessor
from typing_extensions import override

from ..llm.scheduler import SchedulerOutput
from ..llm.static_scheduler import StaticSchedulerOutput
from .basic_llm_processor import BasicLLMProcessor


def _find_runs(token_ids, target_id):
    """返回 token_ids 中 target_id 连续 run 的 [start, end) 列表。"""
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
            raise ValueError("gemma4_unified tokenizer/config 缺少 image_token_id")

        dtype_name = getattr(self.config, "dtype", None) or getattr(
            self.config, "torch_dtype", None
        )
        self.placeholder_dtype = (
            getattr(torch, str(dtype_name).replace("torch.", ""))
            if dtype_name is not None
            else torch.float32
        )

    # ------------------------------------------------------------------ 模板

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
                        f"gemma4_unified chat template 不支持的内容类型: {item_type!r}"
                    )
            normalized.append({"role": message.get("role", "user"), "content": items})
        if tokenize and has_media:
            raise NotImplementedError(
                "gemma4_unified: 带媒体的 apply_chat_template 仅支持 tokenize=False"
                "（Placeholder 展开由 processor.__call__ 完成）"
            )
        return self.processor.apply_chat_template(
            conversation=normalized,
            add_generation_prompt=add_generation_prompt,
            tokenize=tokenize,
            **kwargs,
        )

    # ------------------------------------------------------------------ 预处理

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
                "gemma4_unified: video 输入未支持（已知限制台账 L7）"
            )
        if not images and not audios:
            return self.tokenizer(
                prompt,
                return_tensors=return_tensors,
                add_special_tokens=False,
                **kwargs,
            )
        if return_tensors not in (None, "pt"):
            raise ValueError("gemma4_unified 多模态输入仅支持 return_tensors='pt'")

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
        """严格校验占位 run / 特征 / mask 三者一致，并写入派生键。"""
        input_ids = comp["input_ids"]
        ids = input_ids[0].tolist() if input_ids.ndim == 2 else input_ids.tolist()
        token_types = comp.get("mm_token_type_ids")
        if token_types is None:
            raise RuntimeError(
                "gemma4_unified: HF processor 未返回 mm_token_type_ids"
                "（检查 text_kwargs 的 return_mm_token_type_ids）"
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
                f"gemma4_unified: 图像占位 run 数（{len(image_runs)}）与图像数"
                f"（{num_images}）不一致（检查 prompt 占位符与 images 参数）"
            )
        num_soft = comp.get("num_soft_tokens_per_image")
        for index, (start, end) in enumerate(image_runs):
            if num_soft is not None and int(num_soft[index]) != end - start:
                raise RuntimeError(
                    f"gemma4_unified: 第 {index} 张图占位跨度 {end - start} != "
                    f"num_soft_tokens {int(num_soft[index])}"
                )
            if any(token_types[pos] != 1 for pos in range(start, end)):
                raise RuntimeError(
                    f"gemma4_unified: 图像占位 run [{start},{end}) 的 "
                    "mm_token_type_ids 存在非 1 值"
                )
            if position_ids is not None:
                valid_rows = int((position_ids[index] != -1).all(dim=-1).sum().item())
                if valid_rows != end - start:
                    raise RuntimeError(
                        f"gemma4_unified: 第 {index} 张图有效位置行数 {valid_rows} "
                        f"!= 占位跨度 {end - start}"
                    )

        input_features = comp.get("input_features")
        input_features_mask = comp.get("input_features_mask")
        num_audios = 0 if input_features is None else int(input_features.shape[0])
        if len(audio_runs) != num_audios:
            raise RuntimeError(
                f"gemma4_unified: 音频占位 run 数（{len(audio_runs)}）与音频数"
                f"（{num_audios}）不一致（检查 prompt 占位符与 audios 参数）"
            )
        if num_audios:
            if input_features_mask is None:
                raise RuntimeError("gemma4_unified: 缺少 input_features_mask")
            for index, (start, end) in enumerate(audio_runs):
                frames = int(input_features_mask[index].sum().item())
                if frames != end - start:
                    raise RuntimeError(
                        f"gemma4_unified: 第 {index} 条音频有效帧数 {frames} != "
                        f"占位跨度 {end - start}（检查 feature extractor 与占位展开）"
                    )
                if any(token_types[pos] != 3 for pos in range(start, end)):
                    raise RuntimeError(
                        f"gemma4_unified: 音频占位 run [{start},{end}) 的 "
                        "mm_token_type_ids 存在非 3 值"
                    )

        comp["visual_token_ranges"] = [
            int(value) for run in image_runs for value in run
        ]
        comp["audio_runs"] = [int(value) for run in audio_runs for value in run]

    # ------------------------------------------------------------------ 引擎输入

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
                "gemma4_unified 仅支持静态 KV cache 调度"
                "（LLM(cache_type='static')）；paged 调度未实现（台账 L2）"
            )
        raise ValueError(
            "scheduler_output must be an instance of SchedulerOutput or "
            "StaticSchedulerOutput"
        )

    def _append_gemma4_mm_inputs(self, model_inputs: dict, scheduler_output) -> None:
        if not scheduler_output.is_prefill:
            # decode 不再需要 mm kwargs（图像/音频嵌入已在 prefill 时写入 KV）。
            return
        requests = scheduler_output.scheduled_requests
        if len(requests) != 1:
            raise RuntimeError("gemma4_unified 静态 prefill 仅支持单请求（台账 L2）")
        processed_inputs = requests[0].processed_inputs
        # 纯文本请求的前缀缓存命中是合法快路径（被复用的 KV 前缀即文本嵌入）；
        # 仅多模态请求不得命中复用（媒体嵌入在 prefill 时写入，跳过即缺数据）。
        # 依据：官方 benchmark warmup1+实测3 用完全相同请求，文本必须支持复用。
        has_mm = bool(processed_inputs) and (
            processed_inputs.get("pixel_values") is not None
            or processed_inputs.get("input_features") is not None
        )
        if getattr(scheduler_output, "prefix_hit_len", 0) and has_mm:
            raise RuntimeError(
                "gemma4_unified 多模态 prefill 不支持前缀缓存命中"
                "（has_multimodal_inputs 请求应已被静态调度器排除复用）"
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
                    "gemma4_unified: 缺少 image_position_ids / visual_token_ranges"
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
                raise RuntimeError("gemma4_unified: 缺少 input_features_mask")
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

    # ------------------------------------------------------------------ 占位映射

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
                f"gemma4_unified: 图片占位 run 数 {len(image_runs)} != "
                f"图片数 {len(image_ids)}"
            )
        if len(audio_runs) != len(audio_ids):
            raise RuntimeError(
                f"gemma4_unified: 音频占位 run 数 {len(audio_runs)} != "
                f"音频数 {len(audio_ids)}"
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
