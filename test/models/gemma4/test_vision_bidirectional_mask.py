import json
import os

import numpy as np
import pytest

_HIDDEN_SIZE = 64
_VOCAB_SIZE = 32
_WINDOW = 4
_TOKENS = 10
# A text token at position 7 separates the two vision blocks.
_VISION_SPANS = ((1, 7), (8, 10))


@pytest.fixture(scope="module")
def accelerator():
    pytest.importorskip("_infinilm", exc_type=ImportError)
    from infinilm import _core as infini

    name = os.environ.get("GEMMA4_DEVICE")
    if not name:
        pytest.skip("GEMMA4_DEVICE is not set")
    try:
        device = infini.device(name)
        count = infini.get_device_count(device.type)
    except (RuntimeError, ValueError) as error:
        pytest.skip(f"GEMMA4_DEVICE={name} is unavailable: {error}")
    if device.type == "cpu" or not 0 <= device.index < count:
        pytest.skip(f"GEMMA4_DEVICE={name} is not an available accelerator")
    return infini, device


def _load_weights(engine, infini):
    rng = np.random.default_rng(0)
    hidden = _HIDDEN_SIZE
    intermediate = 2 * hidden

    def signed_weights(shape, scale):
        return rng.choice([-scale, scale], size=shape).astype(np.float32)

    # Use distinct RoPE pairs for Q and K so scores stay away from saturation.
    q = signed_weights((hidden, hidden), 2**-13)
    k = signed_weights((hidden, hidden), 2**-13)
    q[0, 0] = k[1, 0] = 1
    identity = np.eye(hidden, dtype=np.float32)
    layer = {
        "self_attn.q_proj.weight": q,
        "self_attn.k_proj.weight": k,
        "self_attn.v_proj.weight": identity + signed_weights(identity.shape, 2**-10),
        "self_attn.o_proj.weight": identity + signed_weights(identity.shape, 2**-10),
        "mlp.gate_proj.weight": signed_weights((intermediate, hidden), 2**-6),
        "mlp.up_proj.weight": signed_weights((intermediate, hidden), 2**-6),
        "mlp.down_proj.weight": signed_weights((hidden, intermediate), 2**-6),
        "layer_scalar": np.ones(1, dtype=np.float32),
    }
    for name in (
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
        "self_attn.q_norm",
        "self_attn.k_norm",
    ):
        layer[f"{name}.weight"] = np.ones(hidden, dtype=np.float32)

    weights = {
        "model.embed_tokens.weight": signed_weights((_VOCAB_SIZE, hidden), 0.125),
        "model.norm.weight": np.ones(hidden, dtype=np.float32),
        "lm_head.weight": signed_weights((_VOCAB_SIZE, hidden), 0.125),
        **{f"model.layers.0.{name}": value for name, value in layer.items()},
    }
    engine.load_state_dict(
        {
            name: infini.from_list(value.tolist(), dtype=infini.bfloat16)
            for name, value in weights.items()
        }
    )
    engine.process_weights_after_loading()


def _make_prefill(model_dir, accelerator, layer_type):
    from infinilm.cache import StaticKVCacheConfig
    from infinilm.distributed import DistConfig
    from infinilm.infer_engine import InferEngine

    infini, device = accelerator
    config = {
        "model_type": "gemma4",
        "text_config": {
            "model_type": "gemma4_text",
            "dtype": "bfloat16",
            "hidden_size": _HIDDEN_SIZE,
            "hidden_size_per_layer_input": 0,
            "intermediate_size": 2 * _HIDDEN_SIZE,
            "vocab_size": _VOCAB_SIZE,
            "num_hidden_layers": 1,
            "num_attention_heads": 1,
            "num_key_value_heads": 1,
            "head_dim": _HIDDEN_SIZE,
            "max_position_embeddings": 16,
            "sliding_window": _WINDOW,
            "rms_norm_eps": 1e-6,
            "use_bidirectional_attention": "vision",
            "layer_types": [layer_type],
            "rope_parameters": {
                layer_type: {"rope_type": "default", "rope_theta": 10000.0},
            },
        },
    }
    (model_dir / "config.json").write_text(json.dumps(config), encoding="utf-8")
    engine = InferEngine(
        model_dir,
        device=device,
        distributed_config=DistConfig(tp_device_ids=[device.index]),
        cache_config=StaticKVCacheConfig(max_batch_size=1, max_cache_len=16),
    )
    _load_weights(engine, infini)

    def prefill(perturb=None):
        # Each call starts at KV position zero and overwrites the entire input.
        ids = [1] * _TOKENS
        if perturb == 0:
            ids[0] = 2
        blocks = []
        for start, end in _VISION_SPANS:
            features = np.tile([1.0, -1.0] * (_HIDDEN_SIZE // 2), (end - start, 1))
            if perturb is not None and start <= perturb < end:
                features[perturb - start, _HIDDEN_SIZE // 2 :] *= -1
            blocks.append(
                infini.from_list(features.tolist(), dtype=infini.bfloat16).to(device)
            )

        offsets = infini.from_list([0, _TOKENS], dtype=infini.int32)
        result = engine.forward_raw(
            infini.from_list([ids], dtype=infini.int64),
            position_ids=infini.from_list([list(range(_TOKENS))], dtype=infini.int64),
            past_kv_lengths=infini.from_list([0], dtype=infini.int32),
            total_kv_lengths=infini.from_list([_TOKENS], dtype=infini.int32),
            input_offsets=offsets,
            cu_seqlens=offsets,
            projected_media_features=blocks,
            projected_media_positions=[(0, start) for start, _ in _VISION_SPANS],
        )
        hidden = result["hidden_states"]
        assert hidden.device == device and hidden.dtype == infini.bfloat16
        host = hidden.to("cpu").contiguous()
        # NumPy has no native BF16 dtype. Widen the BF16 bit patterns to FP32.
        bits = infini.from_blob(
            host.data_ptr(), host.shape, dtype=infini.uint16, device="cpu", owner=host
        ).to_numpy()
        assert bits.shape == (1, _TOKENS, _HIDDEN_SIZE)
        values = (bits[0].astype(np.uint32) << 16).view(np.float32)
        assert np.isfinite(values).all()
        return values

    return prefill


def test_sliding_vision_bidirectional_mask(tmp_path, accelerator):
    prefill = _make_prefill(tmp_path, accelerator, "sliding_attention")
    baseline = prefill()

    # The last in-window future key in the same block remains visible.
    assert np.max(np.abs(prefill(4)[1] - baseline[1])) > 0.01

    # Position 8 is within the window for queries 5 and 6 in the other block.
    np.testing.assert_array_equal(prefill(8)[5:7], baseline[5:7])

    # Past text and vision keys exactly one window away are masked.
    np.testing.assert_array_equal(prefill(0)[4], baseline[4])
    past_vision = prefill(1)
    assert np.max(np.abs(past_vision[4] - baseline[4])) > 0.01
    np.testing.assert_array_equal(past_vision[5], baseline[5])

    # Future keys in the wide first block are masked at and beyond the boundary.
    for key in (5, 6):
        np.testing.assert_array_equal(
            prefill(key)[1], baseline[1], err_msg=f"key={key}"
        )


def test_full_attention_vision_is_causal(tmp_path, accelerator):
    prefill = _make_prefill(tmp_path, accelerator, "full_attention")
    baseline = prefill()
    np.testing.assert_array_equal(prefill(4)[1], baseline[1])
    assert np.max(np.abs(prefill(1)[4] - baseline[4])) > 0.01
