"""Graph preparation checks for Qwen3-Next on two NVIDIA GPUs."""

import pytest
from _recurrent_prefix_helpers import _load


def test_qwen3_next_static_skips_prepare(monkeypatch, capfd):
    monkeypatch.delenv("INFINILM_REQUIRE_DEVICE_GRAPH", raising=False)
    # Check initialization only. Static prepare cannot isolate recurrent rows.
    llm = _load("INFINILM_QWEN3_NEXT_MODEL", static=True, graph=True)
    try:
        assert "static graph prepare cannot restore" in capfd.readouterr().err
    finally:
        llm.close()


def test_qwen3_next_strict_graph_requires_a_usable_batch(monkeypatch):
    # Four blocks provide two recurrent rows, of which row zero is reserved.
    monkeypatch.setenv("INFINILM_GRAPH_BATCH_SIZES", "2,4")
    monkeypatch.setenv("INFINILM_REQUIRE_DEVICE_GRAPH", "1")
    with pytest.raises(RuntimeError, match="recurrent warmup capacity"):
        _load("INFINILM_QWEN3_NEXT_MODEL", graph=True, num_blocks=4).close()
