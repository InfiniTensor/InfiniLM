"""One-time device conversion; submission is the native bound method."""
from .device import device
from .lib import _infinicore

StreamNotification = _infinicore.StreamNotification


def stream_notification(target, producer, consumer, event_flags,
                        producer_owner, consumer_owner, *, fixed_context=False):
    """Create a native notification; owner objects must retain both handles.

    Flags are backend-specific and must come from the actual runtime contract.
    Explicit fixed_context selects target at construction and requires the same
    backend/ordinal on subsequent submit calls. Complete before every reuse and
    explicitly close on the creating thread, or use the returned context manager.
    """
    return StreamNotification(device(target)._underlying, producer, consumer,
                              event_flags, producer_owner, consumer_owner,
                              fixed_context=fixed_context)


def chunked_stream_transfer(target, producer, consumer, event_flags,
                            producer_owner, consumer_owner, *, elements, chunks,
                            max_group_chunks=1, max_group_elements=None,
                            fixed_context=False, track_completion=False):
    """Create an owner-thread eager chunk pipeline using native notifications.

    Each callback receives a ChunkRange and must enqueue on its corresponding
    stream. Grouping is opt-in and requires operations independent across the
    logical chunks. Bound group size to keep high-priority work responsive.
    Call complete() before reuse and close() before releasing external streams.
    """
    from .chunked_transfer import ChunkedTransfer

    return ChunkedTransfer(
        elements, chunks,
        lambda: stream_notification(target, producer, consumer, event_flags,
                                    producer_owner, consumer_owner,
                                    fixed_context=fixed_context),
        max_group_chunks=max_group_chunks,
        max_group_elements=max_group_elements,
        track_completion=track_completion)
