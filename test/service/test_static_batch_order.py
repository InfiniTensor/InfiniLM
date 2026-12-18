import pytest
from infinilm._v4_profile import PROFILE
from infinilm.llm.request import FinishReason, InferenceRequest, SamplingParams
from infinilm.llm.static_scheduler import StaticScheduler

pytestmark = pytest.mark.skipif(
    PROFILE not in ("block_fp8",),
    reason="Requires the static batch order scheduler configuration",
)


def test_independent_batches_start_in_same_order():
    scheduler = StaticScheduler(
        cache_capacity=3,
        speculative=True,
        prefill_batching=True,
        enable_prefix_caching=False,
    )

    def step(finish=False):
        batch = scheduler.schedule()
        requests = batch.scheduled_requests
        scheduler.accept_model_output(
            requests,
            [r._static_cache_lease_generation for r in requests],
            batch.physical_rows,
        )
        if finish:
            for request in requests:
                request.mark_finished(FinishReason.LENGTH)
        scheduler.complete_requests(requests)
        return batch.physical_rows

    for batch_id in range(2):
        for row in range(3):
            scheduler.add_request(
                InferenceRequest(
                    request_id=f"{batch_id}-{row}",
                    prompt_token_ids=[1, row],
                    sampling_params=SamplingParams(temperature=0, top_k=1),
                )
            )
        assert step() == [0, 1, 2]  # prefill
        assert step() == [0, 1, 2]
        assert step(finish=True) == [1, 2, 0]  # active rows still rotate
