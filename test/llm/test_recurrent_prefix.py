"""Run with INFINILM_QWEN4_MODEL or INFINILM_MAMBA_MODEL on two NVIDIA GPUs."""

import gc
import os
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
from infinilm import _core
from infinilm.infer_engine import InferEngine
from infinilm.llm.llm import LLM, LLMEngine
from infinilm.llm.sampling_params import SamplingParams
from infinilm.moe_config import configure_moe_ep_backend


def _load(variable, *, static=False, graph=False):
    path = os.getenv(variable)
    if not path:
        pytest.skip(f"Set {variable} to run the full-model regression.")
    backend, ep = configure_moe_ep_backend(2, 1, 1, "disabled", path)
    return LLM(
        model_path=path,
        device="cuda",
        tensor_parallel_size=2,
        moe_ep_backend=backend,
        moe_ep_size=ep,
        cache_type="static" if static else "paged",
        max_batch_size=1 if static else 8,
        static_cache_capacity=1,
        max_tokens=600,
        num_blocks=256,
        block_size=256,
        chunked_prefill_size=0 if static else 256,
        attn_backend="default" if static else "flash-attn",
        enable_prefix_caching=True,
        enable_graph=graph,
    )


def _generate(llm, prompts, length=8):
    params = SamplingParams(
        temperature=0.0, top_k=1, top_p=1.0, max_tokens=length, ignore_eos=True
    )
    outputs = llm.generate(prompts=prompts, sampling_params=params, use_tqdm=False)
    return [list(o.outputs[0].token_ids) for o in outputs]


def _check_prefix(llm, static):
    engine = llm.engine
    scheduler = engine.scheduler
    width = 16 if static else 256
    prefix = engine.tokenize(
        " The history of mathematics is rich in discoveries." * 50
    )[:width]
    assert len(prefix) == width
    prompts = {
        "first": prefix + engine.tokenize(" The moon is bright." * 10)[:32],
        "second": prefix + engine.tokenize(" The capital of France is")[:5],
        "unrelated": engine.tokenize(" A sailor returned to port."),
    }
    native = InferEngine.__bases__[0]
    forward = native.forward
    logits = []

    def record(model, inputs):
        result = forward(model, inputs)
        values = engine._logits_to_numpy(_core.Tensor(result.logits))
        logits.append(values.reshape(-1, values.shape[-1])[-1].copy())
        return result

    def generate(name):
        logits.clear()
        ids = _generate(llm, [name])
        # All but the first generated token are produced by decode calls.
        return ids, logits[-len(ids[0])]

    with (
        patch.object(engine, "tokenize", side_effect=prompts.__getitem__),
        patch.object(native, "forward", record),
    ):
        assert scheduler.enable_prefix_caching == (not static)
        # Match the prefill chunk boundaries in the cached and uncached runs.
        with patch.object(scheduler, "enable_prefix_caching", False):
            expected, reference = generate("second")
        generate("first")
        if static:
            actual, restored = generate("second")
        else:
            generate("unrelated")
            snapshots = scheduler.mamba_snapshot_pool
            with patch.object(
                snapshots, "restore_into", wraps=snapshots.restore_into
            ) as restore:
                actual, restored = generate("second")
                restore.assert_called_once()
        np.testing.assert_array_equal(restored, reference)
        assert actual == expected


def test_mamba_static_prefix_isolation():
    llm = _load("INFINILM_MAMBA_MODEL", static=True)
    try:
        _check_prefix(llm, True)
    finally:
        llm.close()


def test_qwen4_static_rejected_before_model_loading(tmp_path):
    (tmp_path / "config.json").write_text('{"model_type":"qwen4_moe"}')
    config = SimpleNamespace(model_path=str(tmp_path), cache_type="static")
    with patch("infinilm.llm.llm.ModelRunner") as runner:
        with pytest.raises(ValueError, match="--enable-paged-attn"):
            LLMEngine(config)
        runner.assert_not_called()


def _qwen4_batches(*, graph):
    llm = _load("INFINILM_QWEN4_MODEL", graph=graph)
    batches = {}
    try:
        if graph:
            _check_prefix(llm, False)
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
