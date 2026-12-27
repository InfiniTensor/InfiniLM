"""Exercise NN expert bindings with non-aligned and aligned local widths."""

import ctypes
import json

import numpy as np
import pytest
from infinilm import _core as core
from infinilm.lib import _infinilm


def _config(width):
    def group(target, layout):
        return {
            "targets": [target],
            "iluvatar": {"gemm_format": layout},
            "weights": dict(type="int", strategy="channel", num_bits=8, symmetric=True),
            "input_activations": dict(
                type="int", strategy="token", num_bits=8, symmetric=True, dynamic=True
            ),
        }

    return {
        "model_type": "qwen3_moe",
        "hidden_size": 64,
        "head_dim": 16,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "num_hidden_layers": 1,
        "moe_intermediate_size": width,
        "attention_bias": False,
        "vocab_size": 128,
        "max_position_embeddings": 32,
        "norm_topk_prob": True,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "hidden_act": "silu",
        "torch_dtype": "bfloat16",
        "quantization_config": {
            "quant_method": "compressed-tensors",
            "format": "iluvatar-mixed",
            "config_groups": {
                "routed_experts": group(r"re:.*\.experts", "NN"),
                "dense_linears": group(
                    r"re:.*\.self_attn\.(q_proj|k_proj|v_proj|o_proj)$", "TN"
                ),
            },
        },
    }


def _engine(config):
    return _infinilm.InferEngine(
        json.dumps(config), _infinilm.DistConfig(1), core.device("cpu")._underlying.type
    )


@pytest.mark.parametrize("width", [64, 96])
def test_nn_weight_loading(width):
    engine = _engine(_config(width))
    layer = "model.layers.0."
    state = engine.state_dict()[0]
    assert core.Tensor(state[layer + "self_attn.q_proj.weight"]).dtype == core.int8
    assert core.Tensor(state[layer + "mlp.gate.weight"]).dtype == core.bfloat16
    for expert in range(2):
        base = f"{layer}mlp.experts.{expert}."
        for i, (proj, shape) in enumerate(
            [("gate", (64, width)), ("up", (64, width)), ("down", (width, 64))]
        ):
            name = base + proj + "_proj.weight"
            value = 1 + expert * 3 + i
            array = np.full(shape, value, dtype=np.int8)
            scale = np.full((shape[1], 1), value * 0.100001, dtype=np.float32)
            engine.load_params(
                {
                    name: core.from_numpy(array)._underlying,
                    name + "_scale": core.from_numpy(scale)._underlying,
                }
            )
            # These CPU views belong to a worker runtime. Read their strided
            # storage directly so the test never dispatches a contiguous copy.
            weight = core.Tensor(state[name])
            rows, cols = shape
            pitch = weight.strides[0]
            storage = (ctypes.c_int8 * ((rows - 1) * pitch + cols)).from_address(
                weight.data_ptr()
            )
            actual = np.ndarray(shape, np.int8, buffer=storage, strides=(pitch, 1))
            np.testing.assert_array_equal(actual, array)
            np.testing.assert_array_equal(
                core.Tensor(state[name + "_scale"]).to_numpy(), scale
            )
        gate = core.Tensor(state[base + "gate_proj.weight"])
        up = core.Tensor(state[base + "up_proj.weight"])
        assert gate.strides[0] == 2 * width
        assert up.data_ptr() - gate.data_ptr() == width


@pytest.mark.parametrize("group", ["routed_experts", "dense_linears"])
def test_wrong_projection_layout(group):
    config = _config(64)
    config["quantization_config"]["config_groups"][group]["iluvatar"]["gemm_format"] = (
        "NT"
    )
    with pytest.raises((ValueError, RuntimeError), match="NN routed experts"):
        _engine(config)


@pytest.mark.parametrize("group", ["routed_experts", "dense_linears"])
@pytest.mark.parametrize("part", ["weights", "input_activations"])
def test_invalid_bit_width(group, part):
    config = _config(64)
    config["quantization_config"]["config_groups"][group][part]["num_bits"] = 4
    with pytest.raises((ValueError, RuntimeError), match="symmetric channel weights"):
        _engine(config)
