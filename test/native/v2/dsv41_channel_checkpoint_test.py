"""Loader-only tests: no device, engine build or model download required."""

import json
import runpy
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

Checkpoint = runpy.run_path(
    str(
        Path(__file__).resolve().parents[3]
        / "python/infinilm/v2/models/deepseek_v41.py"
    )
)["AttentionCheckpoint"]


def checkpoint(root, quantized):
    prefix = "layers.0.attn."
    tensors = {
        "embed.weight": torch.zeros(16, 64, dtype=torch.bfloat16),
        "norm.weight": torch.ones(64, dtype=torch.bfloat16),
        prefix + "attn_sink": torch.zeros(4),
        prefix + "q_norm.weight": torch.ones(64),
        prefix + "kv_norm.weight": torch.ones(32),
    }
    for name, rows in [
        ("wq_a", 64),
        ("wq_b", 128),
        ("wkv", 32),
        ("wo_a", 64),
        ("wo_b", 64),
        ("head", 16),
    ]:
        key = name if name == "head" else prefix + name
        values = torch.arange(rows).unsqueeze(1).repeat(1, 64)
        if name in ("wo_a", "head") and not quantized:
            tensors[key + ".weight"] = values.bfloat16()
        else:
            tensors[key + ".weight"] = values.to(torch.int8)
            tensors[key + ".weight_scale"] = torch.arange(1, rows + 1).float()[:, None]

    schemes = [
        "int4_routed_experts",
        "int8_shared_experts",
        "int8_attn_input",
        "int8_attn_output",
        "int8_indexer_wq_b",
        "int8_engram_wkv",
    ]
    if quantized:
        schemes.extend(["int8_lm_head", "int8_wo_a"])
    groups = {
        "group_" + key: {
            "weights": dict(num_bits=int(key[3]), strategy="channel", symmetric=True),
            "input_activations": dict(
                num_bits=8, strategy="token", dynamic=True, symmetric=True
            ),
        }
        for key in schemes
    }
    config = dict(
        text_config=dict(
            vocab_size=16,
            num_hidden_layers=1,
            o_groups=2,
            num_attention_heads=4,
            head_dim=32,
            o_lora_rank=32,
            index_source_layer_ids=[],
            kv_source_layer_ids=[],
        ),
        quantization_config=dict(
            quant_method="compressed-tensors", config_groups=groups
        ),
    )
    (root / "config.json").write_text(json.dumps(config))
    filename = "tiny.safetensors"
    save_file(tensors, root / filename)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": dict.fromkeys(tensors, filename)})
    )
    return Checkpoint(root, 2, 1, "cpu")


@pytest.mark.parametrize("quantized", [True, False])
def test_projection_shards(tmp_path, quantized):
    loader = checkpoint(tmp_path, quantized)
    for tensors, name, start, dtype in [
        (loader.load(0), "wo_a", 32, torch.bfloat16),
        (loader.load_text_weights(), "head", 8, torch.float32),
    ]:
        assert tensors[name].dtype == (torch.int8 if quantized else dtype)
        rows = torch.arange(start, start * 2)
        assert torch.equal(tensors[name][:, 0], rows)
        if quantized:
            torch.testing.assert_close(tensors[name + "_scale"], rows.float() + 1)
        else:
            assert name + "_scale" not in tensors


def test_missing_channel_scales(tmp_path):
    loader = checkpoint(tmp_path, True)
    del loader.index["head.weight_scale"]
    with pytest.raises(ValueError, match="LM head"):
        loader.load_text_weights()
    del loader.index["layers.0.attn.wo_a.weight_scale"]
    with pytest.raises(ValueError, match="wo_a"):
        loader.load(0)
