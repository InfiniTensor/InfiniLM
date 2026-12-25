import json
import sys

import pytest
from infinilm import OptimizationConfig
from infinilm.base_config import BaseConfig
from infinilm.infer_engine import read_hf_config


def test_unspecified_options_preserve_model_defaults(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["infer", "--model", "fixture"])
    assert BaseConfig().optimizations.overrides() == {}


@pytest.mark.parametrize(
    "name",
    [
        "tp_parallel_lm_head",
        "pack_gdn_input_projections",
        "gdn_fused_output_gate",
        "fuse_shared_expert_into_routed",
        "moe_fused_decode",
    ],
)
@pytest.mark.parametrize(
    ("suffix", "enabled"), [("", True), ("=true", True), ("=false", False)]
)
def test_explicit_optimization_switch(monkeypatch, name, suffix, enabled):
    flag = "--" + name.replace("_", "-") + suffix
    monkeypatch.setattr(sys, "argv", ["infer", "--model", "fixture", flag])
    options = BaseConfig().optimizations
    assert options.overrides() == {name: enabled}
    assert options == OptimizationConfig(**{name: enabled})


def test_reject_non_boolean_optimization():
    with pytest.raises(TypeError, match="tp_parallel_lm_head"):
        OptimizationConfig(tp_parallel_lm_head="false")


def test_mixed_optimization_switches(monkeypatch):
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "infer",
            "--model",
            "fixture",
            "--tp-parallel-lm-head",
            "--moe-fused-decode=false",
        ],
    )
    assert BaseConfig().optimizations == OptimizationConfig(
        tp_parallel_lm_head=True, moe_fused_decode=False
    )


def test_invalid_optimization_value(monkeypatch):
    monkeypatch.setattr(
        sys, "argv", ["infer", "--model", "fixture", "--tp-parallel-lm-head=typo"]
    )
    with pytest.raises(SystemExit) as exc:
        BaseConfig()
    assert exc.value.code == 2


@pytest.mark.parametrize(
    ("configured", "override", "expected"),
    [
        (True, None, True),
        (False, None, False),
        (True, False, False),
        (False, True, True),
        (None, None, None),
    ],
)
def test_lm_head_precedence(tmp_path, configured, override, expected):
    model = {"model_type": "llama", "torch_dtype": "bfloat16"}
    if configured is not None:
        model["tp_parallel_lm_head"] = configured
    path = tmp_path / "config.json"
    path.write_text(json.dumps(model))
    options = OptimizationConfig(tp_parallel_lm_head=override)
    resolved = read_hf_config(tmp_path, optimizations=options)
    if expected is None:
        assert "tp_parallel_lm_head" not in resolved
    else:
        assert resolved["tp_parallel_lm_head"] is expected
    assert json.loads(path.read_text()) == model
