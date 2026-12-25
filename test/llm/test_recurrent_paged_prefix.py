"""Run with INFINILM_RECURRENT_PAGED_MODEL (a paged recurrent model such as Qwen3-Next) on two NVIDIA GPUs."""

import os

import pytest
from _recurrent_prefix_helpers import _check_prefix, _load


def test_recurrent_paged_prefix_snapshot_restore():
    path = os.getenv("INFINILM_RECURRENT_PAGED_MODEL")
    if not path:
        pytest.skip(
            "Set INFINILM_RECURRENT_PAGED_MODEL to run the paged recurrent prefix regression."
        )
    llm = _load("INFINILM_RECURRENT_PAGED_MODEL", static=False, graph=False)
    try:
        _check_prefix(llm, False)
    finally:
        llm.close()
