"""Admission checks run before loading the Mars model or allocating pages."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from infinilm.llm.llm import LLMEngine, RequestBudgetError


@pytest.mark.parametrize(
    "invalid",
    [
        {"enable_prefix_caching": True},
        {"kv_transfer_config": object()},
        {"cache_type": "static"},
        {"block_size": 128},
        {"max_batch_size": 17},
        {"draft_model_path": "draft"},
        {"ngram": True},
    ],
)
def test_compact_kv_requires_exclusive_pages(monkeypatch, invalid):
    monkeypatch.setenv("INFINILM_MARS_COMPACT_KV", "1")
    monkeypatch.setenv("INFINILM_MARS_NGRAM", "1" if invalid.get("ngram") else "0")
    options = dict(
        device="mars",
        enable_prefix_caching=False,
        kv_transfer_config=None,
        max_batch_size=16,
        cache_type="paged",
        block_size=256,
        draft_model_path=None,
    )
    options.update(invalid)
    with pytest.raises(ValueError, match="Compact Mars KV"):
        LLMEngine(SimpleNamespace(**options))


def test_compact_kv_rejects_too_many_tokens_before_enqueue():
    engine = LLMEngine.__new__(LLMEngine)
    engine._compact_mars_kv = True
    engine._max_request_tokens = 8192
    engine.scheduler = Mock()
    engine.check_request_budget(4096, 4096)
    request = SimpleNamespace(
        prompt_token_ids=[1] * 4097, sampling_params=SimpleNamespace(max_tokens=4096)
    )
    with pytest.raises(RequestBudgetError):
        engine.add_request(request)
    engine.scheduler.add_request.assert_not_called()
