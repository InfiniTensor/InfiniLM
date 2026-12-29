"""Qwen4 recurrent-state regressions; run with INFINILM_QWEN4_MODEL on two NVIDIA GPUs."""

import gc
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from _recurrent_prefix_helpers import _check_prefix, _generate, _load
from infinilm.infer_engine import InferEngine
from infinilm.llm.llm import LLMEngine


def test_qwen4_static_rejected_before_model_loading(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen4_moe"}')
    config = SimpleNamespace(model_path=str(tmp_path), cache_type="static")
    with patch("infinilm.llm.llm.ModelRunner") as runner:
        with pytest.raises(ValueError, match="--enable-paged-attn"):
            LLMEngine(config)
        runner.assert_not_called()


def _qwen4_batches(*, graph):
    llm = _load("INFINILM_QWEN4_MODEL", graph=graph, max_tokens=2560)
    batches = {}
    try:
        if graph:
            # The suffix after eight pages crosses the QSA selection boundary.
            _check_prefix(llm, False, prefix_blocks=8)
        native = InferEngine.__bases__[0]
        forward = native.forward
        reports = []

        def record(model, inputs):
            result = forward(model, inputs)
            reports.append(result.execution_report)
            return result

        with patch.object(native, "forward", record):
            for size in (2, 4, 8):
                prompts = [f"The square of {i + 2} is" for i in range(size)]
                results = []
                for order in (prompts, prompts[::-1]):
                    reports.clear()
                    ids = _generate(llm, order)
                    assert len(ids) == size
                    assert all(len(row) == 8 for row in ids)
                    assert len(reports) == 8
                    if graph:
                        assert all(r["device_graph_segments"] for r in reports[1:])
                    else:
                        assert all(r["mode"] == "eager" for r in reports)
                    results.append(ids)
                assert results[0] == results[1][::-1]
                batches[size] = results[0]
        return batches
    finally:
        llm.close()


def test_qwen4_snapshot_and_graph_batch_reordering():
    eager = _qwen4_batches(graph=False)
    # Release scheduler callbacks holding the eager engine before loading another copy.
    gc.collect()
    assert _qwen4_batches(graph=True) == eager
