"""Exercise the TP2 contract's checkpoint-to-rank checks without a GPU."""

import importlib.util
import json
import math
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

SOURCE = Path(__file__).resolve().parents[2] / "python/infinilm/server/tp2_layout.py"
spec = importlib.util.spec_from_file_location("tp2_layout_under_test", SOURCE)
layout = importlib.util.module_from_spec(spec)
spec.loader.exec_module(layout)


@pytest.fixture
def replica(tmp_path, monkeypatch):
    # A tied Llama checkpoint omits the head tensor and can omit head_dim.
    cfg = {
        "hidden_size": 8,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "num_hidden_layers": 1,
        "tie_word_embeddings": True,
    }
    (tmp_path / "config.json").write_text(json.dumps(cfg))
    source = {
        "model.embed_tokens.weight": [16, 8],
        "model.q_proj.bias": [8],
        "model.k_proj.weight": [4, 8],
        "model.o_proj.weight": [8, 8],
    }
    header = json.dumps(
        {name: {"shape": shape} for name, shape in source.items()}
    ).encode()
    (tmp_path / "model.safetensors").write_bytes(
        struct.pack("<Q", len(header)) + header
    )

    def tensor(rank, shape):
        return SimpleNamespace(
            shape=shape,
            dtype="bf16",
            device=SimpleNamespace(index=rank, type="nvidia"),
            numel=lambda: math.prod(shape),
        )

    local = {
        **source,
        "model.q_proj.bias": [4],
        "model.o_proj.weight": [8, 4],
        "lm_head.weight": [16, 8],
    }
    weights = [
        {name: tensor(rank, shape) for name, shape in local.items()}
        for rank in range(2)
    ]
    cache = [[tensor(rank, [2, 3, 4, 1, 4])] for rank in range(2)]
    native = SimpleNamespace(
        InferEngine=SimpleNamespace(
            state_dict=lambda _: weights, get_kv_cache=lambda _: cache
        ),
        _core=SimpleNamespace(
            Device=SimpleNamespace(
                Type=SimpleNamespace(NVIDIA="nvidia", METAX="metax")
            ),
            DataType=SimpleNamespace(BFLOAT16="bf16"),
        ),
    )
    monkeypatch.setitem(sys.modules, "_infinilm", native)
    return (
        SimpleNamespace(device="cuda", model_path=tmp_path, num_blocks=3, block_size=4),
        weights,
        cache,
    )


def test_replicated_kv_head_tied_weights_and_column_bias(replica):
    server, _, _ = replica
    assert layout.verify_layout(None, server) == [
        {"rank": rank, "kv_bytes": 192, "parameter_bytes": 648} for rank in range(2)
    ]


@pytest.mark.parametrize("field,value", [("type", "metax"), ("index", 0)])
def test_rejects_wrong_kv_device(replica, field, value):
    server, _, cache = replica
    setattr(cache[1][0].device, field, value)
    with pytest.raises(ValueError, match="KV.*rank 1"):
        layout.verify_layout(None, server)


@pytest.mark.parametrize("field,value", [("shape", [8, 8]), ("dtype", "fp16")])
def test_rejects_wrong_embedding_on_one_rank(replica, field, value):
    server, weights, _ = replica
    setattr(weights[1]["lm_head.weight"], field, value)
    with pytest.raises(ValueError, match="lm_head.weight.*rank 1"):
        layout.verify_layout(None, server)


def test_rejects_missing_rank(replica):
    server, _, cache = replica
    cache.pop()
    with pytest.raises(ValueError, match="Both TP2 ranks"):
        layout.verify_layout(None, server)
