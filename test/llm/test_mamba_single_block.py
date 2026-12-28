"""Run with INFINILM_MAMBA_MODEL on two NVIDIA GPUs."""

from _recurrent_prefix_helpers import _generate, _load


def test_mamba_paged_single_block():
    llm = _load("INFINILM_MAMBA_MODEL", num_blocks=1)
    try:
        prompt = ["The capital of France is"]
        expected = _generate(llm, prompt)
        assert len(expected[0]) == 8
        _generate(llm, ["A sailor returned to port."])
        assert _generate(llm, prompt) == expected
    finally:
        llm.close()
