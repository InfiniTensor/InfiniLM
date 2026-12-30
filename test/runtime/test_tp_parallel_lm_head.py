import json
import sys

import pytest
from infinilm.base_config import BaseConfig
from infinilm.infer_engine import read_hf_config


@pytest.mark.parametrize(
    "args, expected",
    [
        ([], None),
        (["--tp-parallel-lm-head"], True),
        (["--tp-parallel-lm-head=true"], True),
        (["--tp-parallel-lm-head=false"], False),
    ],
)
def test_tp_parallel_lm_head_cli(monkeypatch, args, expected):
    monkeypatch.setattr(sys, "argv", ["infer", "--model", "fixture", *args])
    assert BaseConfig().tp_parallel_lm_head is expected


def test_reject_non_boolean_override(tmp_path):
    (tmp_path / "config.json").write_text(
        '{"model_type":"llama","torch_dtype":"bfloat16"}'
    )
    with pytest.raises(TypeError, match="tp_parallel_lm_head"):
        read_hf_config(tmp_path, tp_parallel_lm_head="false")


def test_invalid_tp_parallel_lm_head(monkeypatch):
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
    resolved = read_hf_config(tmp_path, tp_parallel_lm_head=override)
    if expected is None:
        assert "tp_parallel_lm_head" not in resolved
    else:
        assert resolved["tp_parallel_lm_head"] is expected
    assert json.loads(path.read_text()) == model
