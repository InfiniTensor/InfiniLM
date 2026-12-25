"""Gemma 4 26B-A4B MoE configuration, checkpoint, parity, and device residency tests."""

import gc
import json
import os
from pathlib import Path

import pytest
from common import inspect_safetensors_headers, load_raw_config, resolve_model_dir

try:
    import torch
except ImportError:
    torch = None


def _tiny_moe_config(*, enable_moe=True, num_experts=8, top_k=2, moe_inter=32):
    text_cfg = {
        "model_type": "gemma4_text",
        "dtype": "bfloat16",
        "hidden_size": 64,
        "hidden_size_per_layer_input": 0,
        "intermediate_size": 64,
        "vocab_size": 128,
        "num_hidden_layers": 2,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_global_key_value_heads": 2,
        "head_dim": 32,
        "global_head_dim": 64,
        "attention_k_eq_v": True,
        "max_position_embeddings": 64,
        "sliding_window": 16,
        "rms_norm_eps": 1e-6,
        "final_logit_softcapping": 30.0,
        "hidden_activation": "gelu_pytorch_tanh",
        "tie_word_embeddings": True,
        "pad_token_id": 0,
        "layer_types": ["sliding_attention", "full_attention"],
        "rope_parameters": {
            "sliding_attention": {"rope_type": "default", "rope_theta": 10000.0},
            "full_attention": {
                "rope_type": "proportional",
                "rope_theta": 1000000.0,
                "partial_rotary_factor": 0.25,
            },
        },
        "enable_moe_block": enable_moe,
    }
    if enable_moe:
        text_cfg.update(
            {
                "num_experts": num_experts,
                "top_k_experts": top_k,
                "moe_intermediate_size": moe_inter,
            }
        )
    return {
        "model_type": "gemma4",
        "dtype": "bfloat16",
        "tie_word_embeddings": True,
        "audio_config": None,
        "vision_config": None,
        "text_config": text_cfg,
    }


def _target_device(native):
    name = os.environ.get("GEMMA4_DEVICE", "metax").lower()
    if native.get_device_count(name) == 0:
        pytest.skip(f"No {name} accelerator available")
    return name


def _save_hf_synthetic_moe(model_dir: Path, cfg: dict):
    from safetensors.torch import save_file
    from transformers import Gemma4Config, Gemma4ForConditionalGeneration

    torch.manual_seed(42)
    hf_cfg = Gemma4Config(**cfg)
    hf_model = Gemma4ForConditionalGeneration(hf_cfg).to(dtype=torch.bfloat16).eval()
    with torch.no_grad():
        for name, param in hf_model.named_parameters():
            if param.ndim >= 2:
                param.normal_(mean=0.0, std=0.05)
            elif "layernorm" in name or name.endswith((".scale", ".per_expert_scale")):
                param.uniform_(0.8, 1.2)
        for name, buf in hf_model.named_buffers():
            if name.endswith("layer_scalar"):
                buf.fill_(0.95)
    state = {k: v.detach().cpu().contiguous() for k, v in hf_model.state_dict().items()}
    state.pop("lm_head.weight", None)
    model_dir.mkdir(parents=True, exist_ok=True)
    (model_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    save_file(state, str(model_dir / "model.safetensors"))
    return hf_model


@pytest.fixture(scope="module")
def native():
    pytest.importorskip("_infinilm", exc_type=ModuleNotFoundError)
    from infinilm import _core

    return _core


def test_moe_config_rejects_invalid_topk(tmp_path, native):
    device = _target_device(native)
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine

    bad_dir = tmp_path / "bad_moe"
    bad_dir.mkdir()
    bad_cfg = _tiny_moe_config(enable_moe=True, num_experts=4, top_k=8)
    (bad_dir / "config.json").write_text(json.dumps(bad_cfg), encoding="utf-8")
    with pytest.raises((ValueError, RuntimeError)):
        InferEngine(
            model_path=str(bad_dir),
            device=native.device(device, 0),
            distributed_config=DistConfig(1),
            enable_graph_compiling=False,
        )


def test_moe_state_dict_isolated_from_dense(tmp_path, native):
    device = _target_device(native)
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine

    dense_dir = tmp_path / "dense"
    moe_dir = tmp_path / "moe"
    dense_dir.mkdir()
    moe_dir.mkdir()
    (dense_dir / "config.json").write_text(
        json.dumps(_tiny_moe_config(enable_moe=False)), encoding="utf-8"
    )
    (moe_dir / "config.json").write_text(
        json.dumps(_tiny_moe_config(enable_moe=True)), encoding="utf-8"
    )

    dense_engine = InferEngine(
        model_path=str(dense_dir),
        device=native.device(device, 0),
        distributed_config=DistConfig(1),
        enable_graph_compiling=False,
    )
    moe_engine = InferEngine(
        model_path=str(moe_dir),
        device=native.device(device, 0),
        distributed_config=DistConfig(1),
        enable_graph_compiling=False,
    )

    dense_keys = set(dense_engine.state_dict_keyname())
    moe_keys = set(moe_engine.state_dict_keyname())
    assert not any(".router." in k or ".experts." in k for k in dense_keys)
    expected_extra = {
        f"model.layers.{layer}.{suffix}"
        for layer in range(2)
        for suffix in (
            "router.proj.weight",
            "router.scale",
            "router.per_expert_scale",
            "experts.gate_up_proj",
            "experts.down_proj",
            "pre_feedforward_layernorm_2.weight",
            "post_feedforward_layernorm_1.weight",
            "post_feedforward_layernorm_2.weight",
        )
    }
    assert moe_keys - dense_keys == expected_extra
    assert dense_keys - moe_keys == set()


_TRACE_PREFIX = "[INFINI_OPS_TRACE_CALLS] "
_TRACE_DETAIL_PREFIX = "[INFINI_OPS_TRACE_CALLS_DETAILED] "
_TRACE_DEVICE_MAP = {
    "cuda": "nvidia",
    "mlu": "cambricon",
    "musa": "moore",
    "npu": "ascend",
}


def _run_step(native, engine, tokens, past, **media):
    total = past + len(tokens)
    offsets = native.from_list([0, len(tokens)], dtype=native.int32)
    return engine.forward_raw(
        input_ids=native.from_list([tokens], dtype=native.int64),
        position_ids=native.from_list([list(range(past, total))], dtype=native.int64),
        past_kv_lengths=native.from_list([past], dtype=native.int32),
        total_kv_lengths=native.from_list([total], dtype=native.int32),
        input_offsets=offsets,
        cu_seqlens=offsets,
        sample_all_positions=False,
        top_k=1,
        **media,
    )


def _trace_entries(trace: str, prefix: str) -> list[dict]:
    return [
        json.loads(line.split(prefix, 1)[1])
        for line in trace.splitlines()
        if prefix in line
    ]


def _assert_device_trace(
    native, err: str, device: str, expected_ops: set[str], output=None
):
    if output is not None:
        assert output["logits"].device.type == native.device(device, 0).type
        assert output["execution_report"]["host_segments"] == 0
    if os.environ.get("INFINI_OPS_TRACE_CALLS") != "1":
        return 0
    expected_type = _TRACE_DEVICE_MAP.get(device, device)
    records = _trace_entries(err, _TRACE_PREFIX)
    assert records
    assert all(rec["device_type"] == expected_type for rec in records)
    if os.environ.get("INFINI_OPS_TRACE_CALLS_DETAILED") == "1":
        detailed = _trace_entries(err, _TRACE_DETAIL_PREFIX)
        assert len(detailed) == len(records)
        for rec in detailed:
            devices = {tensor["device"] for tensor in rec["tensors"]}
            assert devices == {expected_type}, (rec["operator_name"], devices)
    ops = {rec["operator_name"] for rec in records}
    assert expected_ops <= ops
    return len(records)


def _image_prefill_inputs(native, cfg: dict):
    import numpy as np

    vision = cfg["vision_config"]
    pool = vision["pooling_kernel_size"]
    patch_width = 3 * vision["patch_size"] ** 2
    coords = [[x, y] for y in range(pool) for x in range(2 * pool)]
    shape = (len(coords), patch_width)
    patches = np.linspace(-1.0, 1.0, np.prod(shape), dtype=np.float32).reshape(shape)
    return [2, cfg["image_token_id"], cfg["image_token_id"], 3], {
        "pixel_values": [native.from_numpy(patches)],
        "tgt_sizes": [native.from_list(coords, dtype=native.int64)],
        "image_bound": [native.from_list([1, 3], dtype=native.int64)],
        "image_req_ids": [0],
    }


def _logits_fp32(tensor):
    import ctypes

    cpu = tensor.to(tensor.device.__class__("cpu", 0))
    numel = 1
    for dim in cpu.shape:
        numel *= dim
    raw = (ctypes.c_uint16 * numel).from_address(cpu.data_ptr())
    return torch.frombuffer(bytearray(raw), dtype=torch.bfloat16).float()


def test_moe_explicit_ep_config(tmp_path, native):
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    device = _target_device(native)
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    cfg = _tiny_moe_config(enable_moe=True, num_experts=8, top_k=2, moe_inter=32)
    model_dir = tmp_path / "explicit_ep_moe"
    hf_model = _save_hf_synthetic_moe(model_dir, cfg)

    # Mismatched EP topology must be rejected explicitly at construction time.
    with pytest.raises((ValueError, RuntimeError), match="EP topology"):
        InferEngine(
            model_path=str(model_dir),
            device=native.device(device, 0),
            distributed_config=DistConfig(
                1, moe_ep_backend="local_allreduce", moe_ep_size=2
            ),
            enable_graph_compiling=False,
        )

    prompt = [2, 5, 11, 17]
    with torch.no_grad():
        hf_logits = (
            hf_model(
                input_ids=torch.tensor([prompt], dtype=torch.long),
                use_cache=False,
            )
            .logits[0, -1]
            .float()
        )
        expected_tok = int(hf_logits.argmax().item())

    tp_sizes = [1]
    if native.get_device_count(device) >= 2:
        tp_sizes.append(2)

    for tp in tp_sizes:
        dist_cfg = DistConfig(tp, moe_ep_backend="local_allreduce", moe_ep_size=tp)
        assert dist_cfg.moe_ep_backend == "local_allreduce"
        assert dist_cfg.moe_ep_size == tp
        engine = InferEngine(
            model_path=str(model_dir),
            device=native.device(device, 0),
            distributed_config=dist_cfg,
            enable_graph_compiling=False,
        )
        load_model_state_dict_by_file(engine, str(model_dir), dtype=native.bfloat16)
        engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=32))
        out = _run_step(native, engine, prompt, past=0)
        infini_logits = _logits_fp32(out["logits"])
        assert int(infini_logits.argmax().item()) == expected_tok
        assert (infini_logits - hf_logits).abs().max().item() < 0.25
        del out
        del engine
        gc.collect()


def test_synthetic_moe_matches_huggingface_tp1_and_tp2(tmp_path, native, capfd):
    pytest.importorskip("transformers")
    pytest.importorskip("safetensors")
    device = _target_device(native)
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    cfg = _tiny_moe_config(enable_moe=True, num_experts=8, top_k=2, moe_inter=32)
    model_dir = tmp_path / "synthetic_moe"
    hf_model = _save_hf_synthetic_moe(model_dir, cfg)

    prompt = [2, 5, 11, 17, 23, 31]
    with torch.no_grad():
        hf_out = hf_model(
            input_ids=torch.tensor([prompt], dtype=torch.long),
            use_cache=False,
        )
        hf_prefill_logits = hf_out.logits[0, -1].float()
        next_tok = int(hf_prefill_logits.argmax().item())
        hf_decode_out = hf_model(
            input_ids=torch.tensor([prompt + [next_tok]], dtype=torch.long),
            use_cache=False,
        )
        hf_decode_logits = hf_decode_out.logits[0, -1].float()

    tp_sizes = [1]
    if native.get_device_count(device) >= 2:
        tp_sizes.append(2)

    for tp in tp_sizes:
        engine = InferEngine(
            model_path=str(model_dir),
            device=native.device(device, 0),
            distributed_config=DistConfig(tp),
            enable_graph_compiling=False,
        )
        load_model_state_dict_by_file(engine, str(model_dir), dtype=native.bfloat16)
        engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=32))
        capfd.readouterr()

        prefill_out = _run_step(native, engine, prompt, past=0)
        infini_prefill = _logits_fp32(prefill_out["logits"])
        assert int(infini_prefill.argmax().item()) == next_tok
        assert (infini_prefill - hf_prefill_logits).abs().max().item() < 0.25

        decode_out = _run_step(native, engine, [next_tok], past=len(prompt))
        infini_decode = _logits_fp32(decode_out["logits"])
        assert int(infini_decode.argmax().item()) == int(
            hf_decode_logits.argmax().item()
        )
        assert (infini_decode - hf_decode_logits).abs().max().item() < 0.25

        _assert_device_trace(
            native,
            capfd.readouterr().err,
            device,
            {"TopkSoftmax", "MoeAlignBlockSize", "MoeFusedDense"},
            output=decode_out,
        )
        del prefill_out, decode_out
        del engine
        gc.collect()


@pytest.fixture(scope="module")
def real_26b_a4b_engine(native):
    model_dir = resolve_model_dir("26b_a4b")
    if model_dir is None:
        pytest.skip("Set GEMMA4_26B_PATH to run real 26B-A4B MoE verification")

    cfg = load_raw_config(model_dir)
    tc = cfg["text_config"]
    assert tc["enable_moe_block"] is True
    assert tc["num_experts"] == 128
    assert tc["top_k_experts"] == 8
    assert tc["moe_intermediate_size"] == 704
    assert cfg.get("vision_config") is not None
    assert isinstance(cfg.get("image_token_id"), int)
    assert cfg.get("audio_config") is None

    headers = inspect_safetensors_headers(model_dir)
    assert headers["model.language_model.layers.0.experts.gate_up_proj"][0] == [
        128,
        1408,
        2816,
    ]
    assert headers["model.language_model.layers.0.experts.down_proj"][0] == [
        128,
        2816,
        704,
    ]

    device = _target_device(native)
    tp = int(
        os.environ.get(
            "GEMMA4_26B_TP", "2" if native.get_device_count(device) >= 2 else "1"
        )
    )
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine
    from infinilm.modeling_utils import load_model_state_dict_by_file

    engine = InferEngine(
        model_path=str(model_dir),
        device=native.device(device, 0),
        distributed_config=DistConfig(tp),
        enable_graph_compiling=False,
    )
    load_model_state_dict_by_file(engine, str(model_dir), dtype=native.bfloat16)
    return engine, cfg, device


@pytest.mark.parametrize("modality", ("text", "image"))
def test_real_26b_a4b_checkpoint_and_residency(
    native, real_26b_a4b_engine, capfd, modality
):
    from infinilm.cache import StaticKVCacheConfig

    engine, cfg, device = real_26b_a4b_engine
    tc = cfg["text_config"]
    engine.reset_cache(StaticKVCacheConfig(max_batch_size=1, max_cache_len=128))
    capfd.readouterr()

    if modality == "image":
        prompt, media = _image_prefill_inputs(native, cfg)
        prefill_ops = {
            "Cast",
            "Softmax",
            "TopkSoftmax",
            "MoeAlignBlockSize",
            "MoeFusedDense",
            "Gemm",
            "FlashAttnVarlenFunc",
            "Tanh",
            "Argmax",
        }
    else:
        prompt, media = [2, 105, 2364, 107, 908, 106, 107, 105, 4368, 107], {}
        prefill_ops = {
            "TopkSoftmax",
            "MoeAlignBlockSize",
            "MoeFusedDense",
            "Gemm",
            "FlashAttnVarlenFunc",
            "Tanh",
            "Argmax",
        }

    out1 = _run_step(native, engine, prompt, past=0, **media)
    prefill_count = _assert_device_trace(
        native, capfd.readouterr().err, device, prefill_ops, output=out1
    )
    next_tok = int(out1["output_ids"].to_numpy().reshape(-1)[0])

    out2 = _run_step(native, engine, [next_tok], past=len(prompt))
    assert tuple(out2["logits"].shape)[-1] == tc["vocab_size"]
    decode_count = _assert_device_trace(
        native,
        capfd.readouterr().err,
        device,
        {
            "TopkSoftmax",
            "MoeAlignBlockSize",
            "MoeFusedDense",
            "Gemm",
            "FlashAttnWithKvcache",
            "Tanh",
            "Argmax",
        },
        output=out2,
    )
    if os.environ.get("INFINI_OPS_TRACE_CALLS") == "1":
        with capfd.disabled():
            print(
                f"26b_a4b/{modality}/{device}: "
                f"prefill={prefill_count}, decode={decode_count}, CPU compute=0"
            )
