import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "v4", Path(__file__).resolve().parents[2] / "scripts" / "deepseek_v4_profile.py"
)
v4 = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(v4)


@pytest.mark.parametrize(
    "dtype, shape, scale, wo_a, expected",
    [
        ("I8", (2048, 4096), (2048, 1), "BF16", "channel_int8"),
        ("I8", (2048, 4096), (2048, 1), "I8", "full_int8"),
        ("I8", (2048, 2048), (1, 2048), "BF16", "packed_int4"),
        ("F8_E4M3", (2048, 4096), (16, 32), "BF16", "block_fp8"),
    ],
)
def test_layout(dtype, shape, scale, wo_a, expected):
    config = dict(model_type="deepseek_v4", hidden_size=4096, num_hidden_layers=43)
    config["compression_config"] = {"quant_method": "compressed-tensors"}
    if dtype == "F8_E4M3":
        config["expert_dtype"] = "fp8"
    tensors = {
        "layers.2.ffn.experts.0.w1.weight": (dtype, shape),
        "layers.2.ffn.experts.0.w1.scale": ("F32", scale),
        "layers.0.attn.wo_a.weight": (wo_a, (8192, 4096)),
        "layers.0.attn.wo_a.scale": ("F32", (8192, 1)),
    }
    assert v4.detect(config, {}, ["mtp.0.e_proj.weight"], tensors.get) == expected
    tensors["layers.2.ffn.experts.0.w1.scale"] = ("F32", (1,))
    with pytest.raises(ValueError):
        v4.detect(config, {}, ["mtp.0.e_proj.weight"], tensors.get)


@pytest.mark.parametrize("bits", [4, 8])
def test_dspark(bits):
    config = dict(
        model_type="deepseek_v4",
        hidden_size=4096,
        num_hidden_layers=43,
        dspark_block_size=5,
        expert_dtype=f"int{bits}",
    )
    keys = [f"mtp.{i}.e_proj.weight" for i in range(3)]

    def spec(key):
        return (
            ("I32", (2048, 512))
            if key.endswith("weight_packed")
            else ("I8", (2048, 4096))
        )

    assert v4.detect(config, {}, keys, spec) == "dspark"
    with pytest.raises(ValueError):
        v4.detect(config, {}, keys[:1], spec)


def test_dynamic_offset():
    config = dict(model_type="deepseek_v4", hidden_size=4096, num_hidden_layers=43)
    meta = {"model_quant_type": "W8A8_DYNAMIC"}

    def spec(key):
        return ("I8", (1024, 4096)) if key.endswith(".weight") else ("F32", (1024, 1))

    assert v4.detect(config, meta, ["mtp.0.e_proj.weight"], spec) == "dynamic_offset"


def test_checkpoint_command(tmp_path, monkeypatch):
    import json
    import struct
    import subprocess
    import sys

    config = dict(
        model_type="deepseek_v4",
        hidden_size=4096,
        num_hidden_layers=43,
        dspark_block_size=5,
        expert_dtype="int4",
    )
    (tmp_path / "config.json").write_text(json.dumps(config))
    key = "model.layers.2.ffn.experts.0.w1.weight_packed"
    keys = [key, *(f"model.mtp.{i}.e_proj.weight" for i in range(3))]
    index = dict(weight_map=dict.fromkeys(keys, "weights.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps(index))
    header = json.dumps({key: dict(dtype="I32", shape=[2048, 512])}).encode()
    shard = tmp_path / "weights.safetensors"
    shard.write_bytes(struct.pack("<Q", len(header)) + header)
    monkeypatch.setenv("INFINILM_V4_PROFILE", "block_fp8")
    cmd = [
        sys.executable,
        v4.__file__,
        str(tmp_path),
        "--run",
        sys.executable,
        "-c",
        "import os; print(os.environ['INFINILM_V4_PROFILE'])",
    ]
    assert subprocess.check_output(cmd, text=True).strip() == "dspark"
    shard.write_bytes(b"")
    result = subprocess.run(cmd, capture_output=True, text=True)
    assert result.returncode == 2
    assert "Cannot identify checkpoint" in result.stderr
    assert not result.stdout
