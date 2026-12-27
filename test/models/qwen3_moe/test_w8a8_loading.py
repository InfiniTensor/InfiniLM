from unittest.mock import Mock

import infinicore
import torch
from infinilm.modeling_utils import load_model_state_dict_by_file
from safetensors.torch import save_file


def test_preserve_channel_scales(tmp_path):
    prefix = "model.layers.0.mlp.experts.0.up_proj."
    tensors = {
        prefix + "weight": torch.ones(2, 3, dtype=torch.int8),
        prefix + "weight_scale": torch.full((3, 1), 0.1001, dtype=torch.float32),
        "model.layers.0.mlp.gate.weight": torch.ones(1, 2, dtype=torch.float32),
    }
    save_file(tensors, tmp_path / "model.safetensors")
    (tmp_path / "config.json").write_text("{}")
    model = Mock(distributed_config=None)
    model.hf_config = {
        "model_type": "qwen3_moe",
        "quantization_config": {"quant_method": "compressed-tensors"},
    }
    model.state_dict_keyname.return_value = list(tensors)
    load_model_state_dict_by_file(model, str(tmp_path), dtype=infinicore.bfloat16)
    params = model.load_state_dict.call_args.args[0]
    assert params[prefix + "weight"].dtype == infinicore.int8
    assert params[prefix + "weight_scale"].dtype == infinicore.float32
    assert params["model.layers.0.mlp.gate.weight"].dtype == infinicore.bfloat16
