"""Run with INFINILM_MAMBA_MODEL on two NVIDIA GPUs."""

from _recurrent_prefix_helpers import _check_prefix, _load


def test_mamba_static_prefix_isolation():
    llm = _load("INFINILM_MAMBA_MODEL", static=True)
    try:
        _check_prefix(llm, True)
    finally:
        llm.close()
