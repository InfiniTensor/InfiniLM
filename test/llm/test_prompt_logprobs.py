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
