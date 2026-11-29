"""Consumer readiness publishes a complete timestamp, across repeated reuse."""
import time
import pytest


def test_native_ready_publishes_timestamp_before_reuse():
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("native accelerator required")
    from infinilm import _core as core
    if getattr(torch.version, "hip", None) is None:
        pytest.skip("Hygon/ROCm regression")
    producer, consumer = torch.cuda.Stream(), torch.cuda.Stream()
    # Zero means default event flags, avoiding any vendor-specific numeric flag.
    note = core.stream_notification(
        core.device("hygon", 0), producer.cuda_stream, consumer.cuda_stream,
        0, producer, consumer)
    previous = 0
    try:
        for _ in range(64):
            note.submit()
            note.record_completion()
            deadline = time.monotonic() + 5
            while not note.consumer_ready:
                assert time.monotonic() < deadline, "completion callback timed out"
                time.sleep(0)
            timestamp = note.completion_timestamp_ns
            assert timestamp > previous
            previous = timestamp
            note.complete()
            note.reset_completion()
            assert not note.consumer_ready
            assert note.completion_timestamp_ns == 0
    finally:
        note.close()
