"""Shared helpers for recurrent-state prefix regressions (Mamba static, Qwen3-Next/Qwen4 paged)."""

import os
from unittest.mock import patch

import numpy as np
import pytest
from infinilm import _core
from infinilm.infer_engine import InferEngine
from infinilm.llm.llm import LLM
from infinilm.llm.sampling_params import SamplingParams
from infinilm.moe_config import configure_moe_ep_backend


def _load(variable, *, static=False, graph=False, num_blocks=256, max_tokens=600):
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
        max_tokens=max_tokens,
        num_blocks=num_blocks,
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


def _check_prefix(llm, static, *, prefix_blocks=1):
    engine = llm.engine
    scheduler = engine.scheduler
    width = 16 if static else 256 * prefix_blocks
    prefix = engine.tokenize(
        " The history of mathematics is rich in discoveries." * (50 * prefix_blocks)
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
