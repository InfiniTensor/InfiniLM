import os
from pathlib import Path

import pytest
from safetensors import safe_open


def test_qwen3_moe_native_i8_expert_shapes():
    model_dir = os.environ.get("QWEN3_MOE_MODEL_DIR")
    if not model_dir:
        pytest.skip("QWEN3_MOE_MODEL_DIR is not set")

    root = Path(model_dir)
    files = sorted(root.glob("*.safetensors"))
    assert files, f"no safetensors files in {root}"

    expected = {
        "gate_proj.weight": (4096, 1536),
        "up_proj.weight": (4096, 1536),
        "down_proj.weight": (1536, 4096),
        "gate_proj.weight_scale": (1536, 1),
        "up_proj.weight_scale": (1536, 1),
        "down_proj.weight_scale": (4096, 1),
    }
    checked = 0
    for path in files:
        with safe_open(str(path), framework="pt", device="cpu") as tensors:
            for key in tensors.keys():
                if ".mlp.experts." not in key:
                    continue
                suffix = key.split(".mlp.experts.", 1)[1].split(".", 1)[1]
                if suffix not in expected:
                    continue
                assert tuple(tensors.get_slice(key).get_shape()) == expected[suffix], (
                    key
                )
                checked += 1

    assert checked == 94 * 128 * 6
