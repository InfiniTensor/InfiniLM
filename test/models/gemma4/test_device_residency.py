"""Competition §§4.6, 7.5 and 16.3: no operator-level CPU fallback."""

import json
import os
import re
from pathlib import Path

import pytest
from common import load_raw_config, resolve_model_dir

try:
    # Preload PyTorch before _infinilm on MetaX so libtorch initializes before
    # libinfiniops and avoids exit-time global destructor conflicts (SIGABRT).
    import torch  # noqa: F401
except ImportError:
    pass

_GEMMA4_SRC = Path(__file__).resolve().parents[3] / "csrc/models/gemma4"
_TRACE_PREFIX = "[INFINI_OPS_TRACE_CALLS] "
_TRACE_DETAIL_PREFIX = "[INFINI_OPS_TRACE_CALLS_DETAILED] "
_DEVICE_ONLY = r"(?:execution\s*::\s*)?RecordingPolicy\s*::\s*DeviceOnly"
_CPP_TOKENS = re.compile(
    r"""("(?:[^"\\]|\\.)*"|'(?:[^'\\]|\\.)*')|//[^\n]*|/\*[\s\S]*?\*/"""
)
_CPU_REJECTION = re.compile(
    r"\bif\s*\(\s*runtime\.device\(\)\.type\(\)\s*==\s*Device::Type::kCpu\b"
    r"(?:[^{}]|\{[^{}]*\})*?\)\s*\{\s*throw\s+std::invalid_argument\([^;]+;\s*\}"
)


def test_gemma4_source_submits_device_only():
    sources = sorted(_GEMMA4_SRC.glob("*.cpp"))
    assert sources, f"没有找到 Gemma 4 源码：{_GEMMA4_SRC}"
    submitted = 0
    for path in sources:
        source = _CPP_TOKENS.sub(
            lambda match: match[1] or "\n" * match[0].count("\n") or " ",
            path.read_text(encoding="utf-8"),
        )
        aliases = re.findall(
            rf"\bconstexpr\s+auto\s+(\w+)\s*=\s*{_DEVICE_ONLY}\s*;", source
        )
        for call in re.finditer(r"\bsubmit\s*<[^;()]+>\s*\(", source):
            submitted += 1
            args = source[call.end() :]
            policy = re.match(r"\s*runtime\s*,\s*([^,]+),", args)
            line = source.count("\n", 0, call.start()) + 1
            assert policy and (
                re.fullmatch(_DEVICE_ONLY, policy[1].strip())
                or policy[1].strip() in aliases
            ), f"{path.name}:{line} 未提交 DeviceOnly"

        assert not re.search(
            r"::\s*(?:template\s+)?(?:Call|Make)\b|\binfiniop\w*\s*\(", source
        ), f"{path.name} 存在绕过 submit 的 InfiniOps 调用"
        # CPU may only appear in a fail-fast guard. The guarded body must throw.
        assert not re.search(
            r'\b(?:kCpu|INFINI_DEVICE_CPU)\b|"cpu(?::\d+)?"',
            _CPU_REJECTION.sub("", source),
        ), f"{path.name} 存在 CPU 设备执行路径"
    assert submitted, "未发现可检查的 InfiniOps 提交"


@pytest.fixture(scope="module")
def native():
    pytest.importorskip("_infinilm", exc_type=ModuleNotFoundError)
    from infinilm import _core

    return _core


def _synthetic_config():
    return {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "hidden_size": 64,
            "intermediate_size": 128,
            "vocab_size": 64,
            "num_hidden_layers": 2,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "max_position_embeddings": 64,
            "sliding_window": 8,
            "rms_norm_eps": 1e-6,
            "final_logit_softcapping": 30.0,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
                "full_attention": {"rope_type": "proportional", "rope_theta": 10000.0},
            },
        },
        "vision_config": {
            "hidden_size": 64,
            "intermediate_size": 128,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": 64,
            "patch_size": 4,
            "pooling_kernel_size": 2,
            "position_embedding_size": 16,
            "use_clipped_linears": True,
        },
        "audio_config": {
            "hidden_size": 64,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "output_proj_dims": 64,
            "subsampling_conv_channels": [128, 32],
        },
        "image_token_id": 62,
        "audio_token_id": 63,
    }


def _load_synthetic_weights(engine, infini):
    import numpy as np

    rng = np.random.default_rng(0)
    params = {}
    for name, parameter in engine.state_dict()[0].items():
        tensor = infini.Tensor(parameter)
        if name.endswith((".input_min", ".output_min")):
            values = np.full(tensor.shape, -4.0)
        elif name.endswith((".input_max", ".output_max")):
            values = np.full(tensor.shape, 4.0)
        elif name.endswith(".layer_scalar") or (
            "norm" in name and name.endswith(".weight")
        ):
            values = np.ones(tensor.shape)
        else:
            values = rng.normal(0.0, 0.025, size=tensor.shape)
        params[name] = infini.from_list(values.tolist(), dtype=tensor.dtype)
    engine.load_state_dict(params)
    engine.process_weights_after_loading()


@pytest.fixture(scope="module")
def accelerator(native):
    requested = os.environ.get("GEMMA4_DEVICE")
    device = native.device(requested or "metax")
    assert device.type != "cpu", "GEMMA4_DEVICE 必须是加速卡"
    count = native.get_device_count(device.type)
    if requested is None and count == 0:
        pytest.skip("未设置 GEMMA4_DEVICE，本机也没有 MetaX 设备")
    assert 0 <= device.index < count, f"{device} 不可用，设备数为 {count}"
    return device, count


def _model_checkpoints():
    candidates = [
        (variant, resolve_model_dir(variant)) for variant in ("e2b", "e4b", "31b")
    ]
    return [item for item in candidates if item[1] is not None] or [("synthetic", None)]


@pytest.fixture(scope="module", params=_model_checkpoints(), ids=lambda item: item[0])
def resident_model(native, accelerator, tmp_path_factory, request):
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    device, count = accelerator
    variant, model_dir = request.param
    if model_dir is None:
        assert os.environ.get("GEMMA4_REQUIRE_ASSETS") != "1", "缺少 Gemma 4 官方权重"
        model_dir = tmp_path_factory.mktemp("gemma4_residency")
        config = _synthetic_config()
        (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    else:
        config = load_raw_config(model_dir)
        assert config["model_type"] == "gemma4", model_dir
        assert (
            config["text_config"]["num_hidden_layers"]
            == {"e2b": 35, "e4b": 42, "31b": 60}[variant]
        ), f"{model_dir} 与 {variant} 的模型层数不符"

    tp = int(os.environ.get(f"GEMMA4_{variant.upper()}_TP", "1"))
    assert 1 <= tp <= count - device.index, f"{device} 起的可用设备不足以运行 TP={tp}"
    rank_devices = [
        native.device(device.type, device.index + rank) for rank in range(tp)
    ]
    engine = InferEngine(
        model_dir,
        device=device,
        distributed_config=DistConfig(
            tp_device_ids=[rank.index for rank in rank_devices]
        ),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
    )
    if variant == "synthetic":
        _load_synthetic_weights(engine, native)
    else:
        load_model_state_dict_by_file(engine, str(model_dir), dtype=engine.dtype)

    for rank_device, params, caches in zip(
        rank_devices, engine.state_dict(), engine.get_kv_cache(), strict=True
    ):
        assert params and caches, f"{rank_device} 缺少参数或 KV cache"
        for name, param in params.items():
            assert native.Tensor(param).device == rank_device, (rank_device, name)
        for layer, cache in enumerate(caches):
            assert cache.device == rank_device, (rank_device, layer, cache.device)
    return engine, config, variant


def _prefill_inputs(infini, config, modality):
    import numpy as np

    ids = [2, 3]
    if modality == "image":
        vision = config["vision_config"]
        pool = vision["pooling_kernel_size"]
        patch_width = 3 * vision["patch_size"] ** 2
        coords = [[x, y] for y in range(pool) for x in range(2 * pool)]
        shape = (len(coords), patch_width)
        patches = np.linspace(-1.0, 1.0, np.prod(shape), dtype=np.float32).reshape(
            shape
        )
        return [ids[0], *([config["image_token_id"]] * 2), ids[1]], {
            "pixel_values": [infini.from_numpy(patches)],
            "tgt_sizes": [infini.from_list(coords, dtype=infini.int64)],
            "image_bound": [infini.from_list([1, 3], dtype=infini.int64)],
            "image_req_ids": [0],
        }
    if modality == "audio":
        mel_bins = config["audio_config"]["subsampling_conv_channels"][0]
        frames = 20
        tokens = (frames + 3) // 4
        features = np.linspace(-0.5, 0.5, frames * mel_bins, dtype=np.float32).reshape(
            frames, mel_bins
        )
        return [ids[0], *([config["audio_token_id"]] * tokens), ids[1]], {
            "audio_features": [infini.from_numpy(features)],
            "audio_positions": [(0, 1, 1 + tokens)],
        }
    return ids, {}


def _forward_raw(infini, engine, ids, past=0, **media):
    total = past + len(ids)
    offsets = infini.from_list([0, len(ids)], dtype=infini.int32)
    return engine.forward_raw(
        infini.from_list([ids], dtype=infini.int64),
        position_ids=infini.from_list([list(range(past, total))], dtype=infini.int64),
        past_kv_lengths=infini.from_list([past], dtype=infini.int32),
        total_kv_lengths=infini.from_list([total], dtype=infini.int32),
        input_offsets=offsets,
        cu_seqlens=offsets,
        sample_all_positions=False,
        top_k=1,
        **media,
    )


def _trace_entries(trace, prefix):
    return [
        json.loads(line.partition(prefix)[2])
        for line in trace.splitlines()
        if prefix in line
    ]


def _assert_accelerator_forward(output, trace, device, expected_ops, label):
    entries = _trace_entries(trace, _TRACE_PREFIX)
    assert entries, (
        f"{label} 没有 InfiniOps 调用日志，请在启动 pytest 前设置 INFINI_OPS_TRACE_CALLS=1"
    )
    device_type = {
        "cuda": "nvidia",
        "mlu": "cambricon",
        "musa": "moore",
        "npu": "ascend",
    }
    expected_type = device_type.get(device.type, device.type)
    off_device = [entry for entry in entries if entry["device_type"] != expected_type]
    assert not off_device, (
        f"{label} 发现 {len(off_device)} 次非目标设备调用：{off_device[:8]}"
    )
    if os.environ.get("INFINI_OPS_TRACE_CALLS_DETAILED") == "1":
        detailed = _trace_entries(trace, _TRACE_DETAIL_PREFIX)
        assert len(detailed) == len(entries), f"{label} 缺少完整的算子张量设备日志"
        for entry in detailed:
            devices = {tensor["device"] for tensor in entry["tensors"]}
            assert devices == {expected_type}, (label, entry["operator_name"], devices)

    missing_ops = expected_ops - {entry["operator_name"] for entry in entries}
    assert not missing_ops, f"{label} 缺少算子：{missing_ops}"
    assert output["logits"].device == output["hidden_states"].device == device, label
    assert output["execution_report"]["mode"] == "eager", label
    assert output["execution_report"]["host_segments"] == 0, label
    # The worker copies only the sampled IDs to host for the scheduler.
    assert output["output_ids"].device.type == "cpu", label
    assert tuple(output["output_ids"].shape) == (1,), label
    return len(entries)


@pytest.mark.parametrize("modality", ("text", "image", "audio"))
def test_gemma4_forward_stays_on_accelerator(
    native, accelerator, resident_model, capfd, modality
):
    device, _ = accelerator
    engine, config, variant = resident_model
    if modality == "audio" and variant == "31b":
        pytest.skip("Gemma 4 31B 无音频塔")

    media_ops = {
        "text": set(),
        "image": {"Cast", "Softmax"},
        "audio": {"Conv2d", "Conv1d", "MaskedFill"},
    }[modality]
    label = f"{variant}/{modality}/{device}"
    ids, media = _prefill_inputs(native, config, modality)
    capfd.readouterr()
    prefill = _forward_raw(native, engine, ids, **media)
    prefill_count = _assert_accelerator_forward(
        prefill,
        capfd.readouterr().err,
        device,
        {"Gemm", "FlashAttnVarlenFunc", "Tanh", "Argmax"} | media_ops,
        f"{label}/prefill",
    )
    next_token = int(prefill["output_ids"].to_numpy()[0])
    capfd.readouterr()
    decode = _forward_raw(native, engine, [next_token], past=len(ids))
    decode_count = _assert_accelerator_forward(
        decode,
        capfd.readouterr().err,
        device,
        {"Gemm", "FlashAttnWithKvcache", "Tanh", "Argmax"},
        f"{label}/decode",
    )
    with capfd.disabled():
        print(f"{label}: prefill={prefill_count}, decode={decode_count}, CPU compute=0")


def test_gemma4_rejects_cpu_instead_of_falling_back(native, tmp_path):
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine

    config = _synthetic_config()
    del config["vision_config"], config["audio_config"]
    (tmp_path / "config.json").write_text(json.dumps(config), encoding="utf-8")
    with pytest.raises(ValueError, match="Gemma 4 attention requires accelerator"):
        InferEngine(
            tmp_path,
            device=native.device("cpu"),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=64),
        )
