import math

import numpy as np
from infinilm.llm.llm import LLMEngine


def test_prompt_logprobs_are_negative_log_probabilities():
    logits = np.array(
        [[[0.0, math.log(2.0), 0.0, 0.0], [0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
        dtype=np.float32,
    )
    token_ids = [0, 1, 2]

    result = LLMEngine._prompt_logprobs(logits, token_ids)

    assert result[0] is None
    assert math.isclose(result[1], math.log(2.0 / 5.0), rel_tol=1e-6)
    assert math.isclose(result[2], math.log(1.0 / 4.0), rel_tol=1e-6)
    assert all(value < 0 for value in result[1:])


def test_prompt_pages_are_private_and_released_on_error(monkeypatch):
    from types import SimpleNamespace

    import pytest
    from infinilm.llm.cache_manager import BlockManager
    from infinilm.llm.llm import infinicore

    manager = BlockManager(num_blocks=3, block_size=2)
    live, _ = manager.allocate_slots(2)
    engine = LLMEngine.__new__(LLMEngine)
    engine.cache_type = "paged"
    engine.scheduler = SimpleNamespace(cache_manager=manager)
    monkeypatch.setattr(infinicore, "from_list", lambda data, dtype: data)

    with pytest.raises(RuntimeError, match="simulated"):
        with engine._prompt_cache(3) as cache:
            assert cache == {"block_tables": [[1, 2]], "slot_mapping": [2, 3, 4]}
            assert manager.get_total_usable_blocks() == 0
            raise RuntimeError("simulated forward failure")
    assert manager.get_total_usable_blocks() == 2
    with pytest.raises(ValueError, match="Insufficient"):
        with engine._prompt_cache(5):
            raise AssertionError("unavailable pages must not be used")
    with engine._prompt_cache(4) as cache:
        assert set(cache["block_tables"][0]) == {1, 2}
    assert manager.blocks[live[0]].ref_count == 1
    assert manager.get_total_usable_blocks() == 2
    assert not manager.hash_to_block_ids


def test_static_prompt_scoring_needs_no_pages():
    engine = LLMEngine.__new__(LLMEngine)
    engine.cache_type = "static"
    with engine._prompt_cache(3) as cache:
        assert cache == {}


def test_prompt_length_rejected_before_allocating_pages():
    from types import SimpleNamespace

    import pytest
    from infinilm.llm.request import RequestBudgetError

    engine = LLMEngine.__new__(LLMEngine)
    engine.config = SimpleNamespace(max_cache_len=3)
    engine._max_request_tokens = 2
    for ids in ([1], [1, 2, 3], [1, 2, 3, 4]):
        with pytest.raises(RequestBudgetError):
            engine.prompt_logprobs(ids)
