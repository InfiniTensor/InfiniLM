"""Gemma 4 推理对拍使用本地官方权重与媒体固定样例。

设置 GEMMA4_E2B_PATH / GEMMA4_E4B_PATH / GEMMA4_31B_PATH（或 GEMMA4_*_DIR）
指向 checkpoint 目录。图像与音频分别使用 GEMMA4_IMAGE_PATH、
GEMMA4_SECOND_IMAGE_PATH、GEMMA4_AUDIO_PATH、GEMMA4_SECOND_AUDIO_PATH。
GEMMA4_REQUIRE_ASSETS=1 将所选测试缺少的输入视为失败。
GEMMA4_DEVICE 默认为 metax；GEMMA4_HF_DEVICE 默认在单卡用 cuda:0、多卡用 auto（无卡退回 cpu）。
多卡可按模型设置 GEMMA4_E2B_TP、GEMMA4_E4B_TP 或 GEMMA4_31B_TP。
运行 pytest test/models/gemma4 -rs 并检查每个必选模型/模态的状态。
"""

import json
import os
import subprocess
import sys
import tempfile
from contextlib import closing
from itertools import zip_longest
from pathlib import Path

try:
    # Preload PyTorch before _infinilm on MetaX so libtorch initializes before
    # libinfiniops and avoids exit-time global destructor conflicts (SIGABRT).
    import torch  # noqa: F401
except ImportError:
    pass

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import DEFAULT_MODEL_ENVS, resolve_model_dir  # noqa: E402

_LAYERS = {"E2B": 35, "E4B": 42, "31B": 60}
_NEW_TOKENS = 16
_MAX_BF16_TIE_RANK = 3
_MAX_BF16_TIE_GAP = 0.5
_MIN_TEXT_EXACT_MATCHES = 20


def _resolve_model_asset(variant: str) -> Path:
    path = resolve_model_dir(variant)
    if path is None:
        env_names = " 或 ".join(DEFAULT_MODEL_ENVS[variant.lower()])
        message = f"缺少 Gemma 4 对拍权重，请设置 {env_names}"
        if os.environ.get("GEMMA4_REQUIRE_ASSETS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    assert (path / "config.json").is_file(), (
        f"{variant} 缺少 config.json，目录为 {path}"
    )
    return path


def _asset_path(name: str) -> Path:
    value = os.environ.get(name)
    if not value:
        message = f"缺少 Gemma 4 对拍输入，请设置 {name}"
        if os.environ.get("GEMMA4_REQUIRE_ASSETS") == "1":
            pytest.fail(message)
        pytest.skip(message)
    path = Path(value).expanduser().resolve()
    assert path.is_file(), f"{name} 文件不存在，路径为 {path}"
    return path


def _messages(prompt, modality, assets, *, reference):
    content = []
    for index, asset in enumerate(assets, start=1):
        if len(assets) > 1:
            content.append({"type": "text", "text": f"{modality.title()} {index}:"})
        if reference or (modality == "audio" and index > 1):
            content.append({"type": modality, "path": str(asset)})
        else:
            field = f"{modality}_url"
            content.append({"type": field, field: {"url": str(asset)}})
    content.append({"type": "text", "text": prompt})
    return [{"role": "user", "content": content}]


def _assert_tokens(actual, expected, label):
    for position, (got, want) in enumerate(zip_longest(actual, expected)):
        assert got == want, (
            f"{label} 在第 {position + 1} 个 token 不一致，"
            f"InfiniLM 为 {got}，Hugging Face 为 {want}。"
            f"长度分别为 {len(actual)} 和 {len(expected)}。"
        )


def _default_hf_device(tp: int) -> str:
    configured = os.environ.get("GEMMA4_HF_DEVICE")
    if configured:
        return configured
    import torch

    if not torch.cuda.is_available():
        return "cpu"
    return "auto" if tp > 1 else "cuda:0"


def _load_hf_reference(spec):
    import torch
    import transformers

    pinned = os.environ.get("GEMMA4_HF_VERSION")
    if pinned:
        assert transformers.__version__ == pinned, (
            f"Gemma 4 对拍指定 Transformers {pinned}，实际为 {transformers.__version__}"
        )

    model_path = spec["model_path"]
    modality = spec["modality"]
    device = spec["device"]
    processor = transformers.AutoProcessor.from_pretrained(
        model_path, local_files_only=True
    )
    load_kwargs = {
        "dtype": "auto",
        "attn_implementation": "eager",
        "local_files_only": True,
    }
    if device == "auto":
        model = transformers.AutoModelForImageTextToText.from_pretrained(
            model_path, device_map="auto", **load_kwargs
        ).eval()
        input_device = next(model.parameters()).device
    else:
        model = (
            transformers.AutoModelForImageTextToText.from_pretrained(
                model_path, **load_kwargs
            )
            .to(device)
            .eval()
        )
        input_device = torch.device(device)

    if modality == "audio" and model.model.audio_tower._supports_attention_backend:
        # The original audio tower used a boolean mask with its own attention.
        # Newer HF versions specialize the tower for the eager additive mask.
        model.model.audio_tower.config._attn_implementation = "sdpa"

    return model, processor, input_device


def _hf_features(processor, input_device, prompt, modality, assets):
    import torch

    features = processor.apply_chat_template(
        _messages(prompt, modality, assets, reference=True),
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",
    )
    return {
        key: value.to(input_device) if torch.is_tensor(value) else value
        for key, value in features.items()
    }


def _run_hf_reference_cli(spec):
    import torch

    model, processor, input_device = _load_hf_reference(spec)
    modality = spec["modality"]
    results = []
    with torch.inference_mode():
        for name, prompt, assets in spec["cases"]:
            features = _hf_features(processor, input_device, prompt, modality, assets)
            if modality == "image":
                assert features["pixel_values"].shape[0] == len(assets), name
                assert (features["mm_token_type_ids"] == 1).any(), name
            elif modality == "audio":
                mask = features["input_features_mask"]
                lengths = mask[:, ::4].sum(-1).tolist()
                assert len(lengths) == len(assets) and all(lengths), name
                if len(assets) > 1:
                    assert len(set(lengths)) == len(assets), name
                assert (features["mm_token_type_ids"] == 3).any(), name

            input_ids = features["input_ids"][0].tolist()
            if name == "long-context":
                assert len(input_ids) > 1024, "长文本用例应越过三个模型的滑窗"
            output = model.generate(
                **features,
                max_new_tokens=_NEW_TOKENS,
                do_sample=False,
                num_beams=1,
                temperature=1.0,
                top_p=1.0,
                top_k=50,
                use_cache=True,
            )
            output_ids = output[0, len(input_ids) :].tolist()
            assert 0 < len(output_ids) <= _NEW_TOKENS, f"{name} 的参考生成长度无效"
            results.append((input_ids, output_ids))
    assert any(len(output_ids) > 1 for _, output_ids in results), "缺少连续解码覆盖"
    return results


def _assert_generation_stop(actual, finish_reason, eos_ids, label):
    stopped_at_eos = actual[-1] in eos_ids
    assert not eos_ids.intersection(actual[:-1]), f"{label} 在 EOS 后继续生成"
    assert stopped_at_eos == (finish_reason == "eos_token"), (
        f"{label} 的最后一个 token 与停止原因 {finish_reason} 不符"
    )
    assert stopped_at_eos or len(actual) == _NEW_TOKENS, (
        f"{label} 未达到生成长度上限便停止，且最后一个 token 不是 EOS"
    )


def _run_hf_teacher_forcing_cli(spec):
    import torch

    model, processor, input_device = _load_hf_reference(spec)
    modality = spec["modality"]
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or ())
    with torch.inference_mode():
        for label, prompt, assets, input_ids, actual, finish_reason in spec["cases"]:
            _assert_generation_stop(actual, finish_reason, eos_ids, label)
            features = _hf_features(processor, input_device, prompt, modality, assets)
            _assert_tokens(
                features["input_ids"][0].tolist(), input_ids, f"{label} 输入"
            )
            input_tensor = features["input_ids"]
            continuation = input_tensor.new_tensor([actual[:-1]])
            features["input_ids"] = torch.cat((input_tensor, continuation), dim=-1)
            if "attention_mask" in features:
                mask = features["attention_mask"]
                features["attention_mask"] = torch.cat(
                    (mask, mask.new_ones(continuation.shape)), dim=-1
                )
            if "mm_token_type_ids" in features:
                types = features["mm_token_type_ids"]
                features["mm_token_type_ids"] = torch.cat(
                    (types, types.new_zeros(continuation.shape)), dim=-1
                )
            # The last len(actual) logits start at the final prompt token.
            scores = (
                model(**features, use_cache=False, logits_to_keep=len(actual))
                .logits[0]
                .float()
            )
            assert scores.shape[0] == len(actual), f"{label} 的 HF logits 长度不符"
            top_values, top_ids = scores.topk(_MAX_BF16_TIE_RANK, dim=-1)
            for position, (token, ids, values) in enumerate(
                zip(actual, top_ids.tolist(), top_values.tolist(), strict=True), start=1
            ):
                assert (
                    token in ids
                    and values[0] - values[ids.index(token)] <= _MAX_BF16_TIE_GAP
                ), (
                    f"{label} 在第 {position} 个 token 偏离 Hugging Face，"
                    f"InfiniLM 为 {token}，HF top-{_MAX_BF16_TIE_RANK}="
                    f"{list(zip(ids, values, strict=True))}。"
                )


def _run_hf_subprocess(entry_point, spec):
    # Isolate HF from the InfiniLM engine and release its accelerator memory on exit.
    test_dir = str(Path(__file__).resolve().parent)
    with tempfile.TemporaryDirectory(prefix="gemma4_hf_ref_") as tmp:
        spec_path = Path(tmp) / "spec.json"
        out_path = Path(tmp) / "out.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        subprocess.run(
            [
                sys.executable,
                "-c",
                "from pathlib import Path; import json, sys; "
                "sys.path.insert(0, sys.argv[1]); import conftest; "
                "spec = json.loads(Path(sys.argv[3]).read_text(encoding='utf-8')); "
                "result = getattr(conftest, sys.argv[2])(spec); "
                "Path(sys.argv[4]).write_text(json.dumps(result), encoding='utf-8')",
                test_dir,
                entry_point.__name__,
                str(spec_path),
                str(out_path),
            ],
            check=True,
        )
        return json.loads(out_path.read_text(encoding="utf-8"))


@pytest.fixture
def check_gemma4_generation():
    def check(variant, modality, cases):
        variant_upper = variant.upper()
        model_path = _resolve_model_asset(variant_upper)
        config = json.loads((model_path / "config.json").read_text(encoding="utf-8"))
        assert config.get("model_type") == "gemma4", f"{model_path} 需要 Gemma 4 权重"
        assert (
            config.get("text_config", {}).get("num_hidden_layers")
            == _LAYERS[variant_upper]
        ), f"{model_path} 的层数与 {variant_upper} 不符"
        resolved = [
            (name, prompt, [str(_asset_path(key)) for key in keys])
            for name, prompt, keys in cases
        ]
        for name, _, assets in resolved:
            assert len(assets) == len(set(assets)), f"{name} 需要不同的媒体文件"

        from infinilm import LLM, SamplingParams

        tp = int(os.environ.get(f"GEMMA4_{variant_upper}_TP", "1"))
        hf_spec = {
            "model_path": str(model_path),
            "modality": modality,
            "device": _default_hf_device(tp),
        }
        references = _run_hf_subprocess(
            _run_hf_reference_cli, {**hf_spec, "cases": resolved}
        )
        parameters = SamplingParams(
            temperature=1.0, top_k=1, top_p=1.0, max_tokens=_NEW_TOKENS
        )
        max_cache_len = max(len(input_ids) for input_ids, _ in references) + _NEW_TOKENS
        exact_matches = 0
        diverged = []
        with closing(
            LLM(
                model_path=str(model_path),
                device=os.environ.get("GEMMA4_DEVICE", "metax"),
                dtype="bfloat16",
                tensor_parallel_size=tp,
                cache_type="static",
                max_batch_size=1,
                max_tokens=_NEW_TOKENS,
                max_cache_len=max_cache_len,
                enable_prefix_caching=False,
            )
        ) as llm:
            for (name, prompt, assets), (input_ids, output_ids) in zip(
                resolved, references, strict=True
            ):
                (result,) = llm.chat(
                    _messages(prompt, modality, assets, reference=False),
                    sampling_params=parameters,
                    use_tqdm=False,
                )
                label = f"{variant_upper}/{modality}/{name}"
                assert result.finished, f"{label} 的请求未结束"
                finish_reason = getattr(result.finish_reason, "value", None)
                assert finish_reason in {"eos_token", "length"}, (
                    f"{label} 的请求异常结束，原因为 {result.finish_reason}"
                )
                (completion,) = result.outputs
                _assert_tokens(result.prompt_token_ids, input_ids, f"{label} 输入")
                actual = list(completion.token_ids)
                assert 0 < len(actual) <= _NEW_TOKENS, f"{label} 的生成长度无效"
                assert len(actual) == _NEW_TOKENS or finish_reason == "eos_token", (
                    f"{label} 在长度上限前停止，原因却为 {finish_reason}"
                )
                if actual == output_ids:
                    exact_matches += 1
                else:
                    diverged.append(
                        (
                            label,
                            prompt,
                            assets,
                            input_ids,
                            actual,
                            finish_reason,
                        )
                    )
                if name == "long-context":
                    assert "CEDAR" in completion.text, (
                        f"{label} 未准确召回长上下文口令 CEDAR：{completion.text!r}"
                    )
        if diverged:
            del llm
            _run_hf_subprocess(
                _run_hf_teacher_forcing_cli, {**hf_spec, "cases": diverged}
            )
        if modality == "text" and len(resolved) >= _MIN_TEXT_EXACT_MATCHES:
            assert exact_matches >= _MIN_TEXT_EXACT_MATCHES, (
                f"{variant_upper}/{modality} 严格逐 token 一致仅 {exact_matches}/{len(resolved)}，"
                f"低于最低要求 {_MIN_TEXT_EXACT_MATCHES}"
            )

    return check
