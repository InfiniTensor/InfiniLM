import json

import pytest


@pytest.fixture(scope="module")
def cpu_engine(tmp_path_factory):
    infini = pytest.importorskip("infinilm._core", exc_type=ImportError)
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine

    model_dir = tmp_path_factory.mktemp("projected_media_cpu")
    variant = {
        "model_type": "llama",
        "dtype": "float32",
        "hidden_size": 16,
        "intermediate_size": 32,
        "vocab_size": 32,
        "num_hidden_layers": 1,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 8,
        "max_position_embeddings": 16,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
    }
    (model_dir / "config.json").write_text(json.dumps(variant), encoding="utf-8")
    engine = InferEngine(
        model_dir,
        device=infini.device("cpu"),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=8),
    )
    return engine, infini


@pytest.mark.parametrize(
    ("case", "error"),
    [
        ("different-device", "same device"),
        ("outside-current-prefill", "current input"),
        ("overlap", "overlap"),
        ("missing-positions", "provided together"),
        ("outside-cache", "static cache"),
    ],
)
def test_reject_invalid_projected_media(cpu_engine, case, error):
    engine, infini = cpu_engine
    block = infini.from_list([[0.0] * 16] * 2, dtype=infini.float32)
    features = [block]
    positions = [(0, 1)]
    past, total = 2, 6
    if case == "different-device":
        # A tagged external view exercises the device check without a GPU.
        # A mismatched tag must be rejected before reading the borrowed pointer.
        features = [
            infini.from_blob(
                block.data_ptr(),
                [2, 16],
                dtype=block.dtype,
                device="nvidia",
                owner=block,
            )
        ]
    elif case == "outside-current-prefill":
        positions = [(0, 3)]
    elif case == "overlap":
        features = [block, block]
        positions = [(0, 2), (0, 1)]
    elif case == "missing-positions":
        positions = None
    elif case == "outside-cache":
        past, total = 6, 10

    with pytest.raises(ValueError, match=error):
        engine.forward_raw(
            infini.from_list([[1, 2, 3, 4]], dtype=infini.int64),
            position_ids=infini.from_list(
                [list(range(past, total))], dtype=infini.int64
            ),
            past_kv_lengths=infini.from_list([past], dtype=infini.int32),
            total_kv_lengths=infini.from_list([total], dtype=infini.int32),
            input_offsets=infini.from_list([0, 4], dtype=infini.int32),
            cu_seqlens=infini.from_list([0, total], dtype=infini.int32),
            projected_media_features=features,
            projected_media_positions=positions,
        )


def test_gemma4_rejects_cpu_execution(tmp_path):
    infini = pytest.importorskip("infinilm._core", exc_type=ImportError)
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.infer_engine import InferEngine

    variant = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "hidden_size": 16,
            "intermediate_size": 32,
            "vocab_size": 32,
            "num_hidden_layers": 2,
            "num_attention_heads": 2,
            "num_key_value_heads": 1,
            "head_dim": 8,
            "max_position_embeddings": 16,
            "sliding_window": 8,
            "rms_norm_eps": 1e-6,
            "layer_types": ["sliding_attention", "full_attention"],
            "rope_parameters": {
                "sliding_attention": {"rope_type": "default", "rope_theta": 10000},
                "full_attention": {"rope_type": "proportional", "rope_theta": 10000},
            },
        },
    }
    (tmp_path / "config.json").write_text(json.dumps(variant), encoding="utf-8")
    with pytest.raises(ValueError, match="Gemma 4 attention requires accelerator"):
        InferEngine(
            tmp_path,
            device=infini.device("cpu"),
            cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=8),
        )
