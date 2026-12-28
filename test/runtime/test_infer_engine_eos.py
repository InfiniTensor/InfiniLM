from types import SimpleNamespace

import pytest
from infinilm.infer_engine import InferEngine


@pytest.mark.parametrize(
    ("generation_eos", "model_eos", "expected"),
    [
        (0, 2, [0]),
        ([2, 3], 1, [2, 3]),
        ([], 0, [0]),
        ([], [2, 3], [2, 3]),
        (None, 2, [2]),
        (None, [], []),
        ([], None, []),
    ],
)
def test_eos_token_id_priority(generation_eos, model_eos, expected):
    engine = SimpleNamespace(
        hf_generation_config={"eos_token_id": generation_eos},
        hf_config={"eos_token_id": model_eos},
    )
    assert InferEngine.eos_token_id.fget(engine) == expected
