from contextlib import contextmanager
from types import SimpleNamespace as NS
from unittest.mock import Mock

import pytest
from infinilm.llm.model_runner.history_lookup import accept, propose, verify_lookup


def test_lookup_uses_only_a_prior_occurrence():
    assert propose([]) is None
    assert propose([1, 2, 3, 1]) is None
    assert propose([1, 2, 3, 1, 2]) == [3, 1, 2]
    assert propose([1, 2, 1, 2]) == [1, 2, 1]
    assert propose([7, 7, 7]) == [7, 7, 7]
    assert propose([1, 2] + list(range(3, 140)) + [1, 2]) is None


@pytest.mark.parametrize("index", range(4))
def test_every_rejection_keeps_the_correction(index):
    target = [1, 2, 3, 4]
    target[index] = 42
    assert accept([1, 2, 3], target) == target[: index + 1]


def request(length=8):
    return NS(
        sampling_params=NS(top_k=1, temperature=0, max_tokens=20),
        generated_token_ids=[1, 2, 1, 2],
        block_table=[0],
        slot_mapping=[length - 1],
        get_total_length=lambda: length,
    )


def test_skip_unusable_batches():
    runner = NS(config=NS(block_size=256))
    batch = NS(is_prefill=False, scheduled_requests=[], speculative_cache_ops=Mock())
    for req in [request(254), request()]:
        if req.get_total_length() == 8:
            req.sampling_params.max_tokens = 7
        batch.scheduled_requests = [req]
        assert verify_lookup(runner, batch) is None
    req = request()
    req.sampling_params.top_k = 5
    req.sampling_params.temperature = 1
    batch.scheduled_requests = [req]
    assert verify_lookup(runner, batch) is None
    batch.is_prefill = True
    batch.scheduled_requests = [request()]
    assert verify_lookup(runner, batch) is None
    batch.speculative_cache_ops.verify_batch.assert_not_called()


@pytest.mark.parametrize("bad", [False, True])
def test_only_verified_kv_is_published(bad):
    reservation = Mock()

    @contextmanager
    def verify_batch(candidates):
        for i, c in enumerate(candidates):
            c["block_table"] = [i]
            c["slot_mapping"] = [256 * i + j for j in (8, 9, 10)]
        yield reservation

    first, second = request(), request()
    second.block_table = [1]
    second.slot_mapping = [263]
    batch = NS(
        scheduled_requests=[first, second],
        is_prefill=False,
        speculative_cache_ops=NS(verify_batch=verify_batch),
    )
    engine = Mock()
    output = Mock()
    output.to_numpy.return_value.tolist.return_value = (
        [1] if bad else [1, 9, 8, 7, 1, 2, 1, 3]
    )
    engine.forward_raw.return_value = {"output_ids": output}
    runner = NS(model_engine=engine, config=NS(block_size=256))
    if bad:
        with pytest.raises(RuntimeError, match="verification output"):
            verify_lookup(runner, batch)
        reservation.commit.assert_not_called()
    else:
        assert verify_lookup(runner, batch) == [[1, 9], [1, 2, 1, 3]]
        reservation.commit.assert_called_once_with([9, 11])
    reservation.mark_submitted.assert_called_once()
    reservation.mark_completed.assert_called_once()
    inputs = engine.forward_raw.call_args.kwargs
    assert inputs["position_ids"].to_numpy().tolist() == [7, 8, 9, 10] * 2
    assert inputs["slot_mapping"].to_numpy().tolist() == [
        7,
        8,
        9,
        10,
        263,
        264,
        265,
        266,
    ]
    assert inputs["input_offsets"].to_numpy().tolist() == [0, 4, 8]
    assert inputs["sample_all_positions"]
