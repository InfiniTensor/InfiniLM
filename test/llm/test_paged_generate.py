from types import SimpleNamespace

import pytest
from infinilm import _core as core
from infinilm.infer_engine import GenerationConfig, InferEngine


class _Engine:
    has_mamba_cache = False
    enable_paged_attn = True
    position_id_axes = 1
    eos_token_id = []

    def __init__(self):
        self.calls = []

    def get_cache_config(self):
        return SimpleNamespace(block_size=lambda: 4)

    def __call__(self, **kwargs):
        # Snapshot metadata before the next step reuses the buffers.
        data = {
            key: val.to_numpy().tolist()
            for key, val in kwargs.items()
            if isinstance(val, core.Tensor)
        }
        self.calls.append(data)
        offsets = data["input_offsets"]
        tokens = [data["input_ids"][0][i - 1] + 1 for i in offsets[1:]]
        return core.from_list(tokens, dtype=core.int64)


@pytest.mark.parametrize(
    "budget,top_k,groups",
    [
        (10, 1, [2, 2, 1]),
        (1, 1, [1] * 5),
        (25, 1, [5]),
        (0, 1, [5]),
        (10, 2, [5]),
    ],
)
def test_paged_generation_prefill(monkeypatch, budget, top_k, groups):
    monkeypatch.setenv("INFINILM_MAX_NUM_BATCHED_TOKENS", str(budget))
    engine = _Engine()
    prompts = [[10 * i + j for j in range(5)] for i in range(5)]
    outputs = InferEngine.generate(
        engine,
        core.from_list(prompts, dtype=core.int64),
        GenerationConfig(max_new_tokens=3, top_k=top_k, stop_on_eos=False),
    )
    assert [x.to_numpy().tolist() for x in outputs] == [
        [10 * i + p for i in range(5)] for p in (5, 6, 7)
    ]
    assert len(engine.calls) == len(groups) + 2
    blocks = [[2 * i, 2 * i + 1] for i in range(5)]
    start = 0
    for r, call in zip(groups, engine.calls):
        assert call["input_ids"] == [sum(prompts[start : start + r], [])]
        assert call["block_tables"] == blocks[start : start + r]
        assert call["position_ids"] == list(range(5)) * r
        assert call["past_kv_lengths"] == [0] * r
        assert call["total_kv_lengths"] == [5] * r
        assert (
            call["cu_seqlens"] == call["input_offsets"] == list(range(0, r * 5 + 1, 5))
        )
        assert call["slot_mapping"] == [
            8 * i + j for i in range(start, start + r) for j in range(5)
        ]
        start += r
    for t, call in enumerate(engine.calls[-2:], 5):
        assert call["block_tables"] == blocks
        assert call["past_kv_lengths"] == [t] * 5
        assert call["slot_mapping"] == [8 * i + t for i in range(5)]
