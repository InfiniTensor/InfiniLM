"""Owner-thread eager transfers with bounded coalescing of adjacent chunks.

Callbacks must enqueue work on the producer/consumer streams bound to the
notifications. A callback may combine adjacent chunks only when its operation
preserves their independent results. This is an eager API, not a graph recorder.
"""

from dataclasses import dataclass
from threading import get_ident


@dataclass(frozen=True)
class ChunkRange:
    first_chunk: int
    stop_chunk: int
    begin: int
    end: int


def plan_chunks(elements, chunks, *, max_group_chunks=1, max_group_elements=None):
    """Partition every element exactly once, including uneven final chunks.

    Coalescing is opt-in. The element limit is strict: an individual logical
    chunk must fit it. Zero elements require zero chunks and produce no work.
    """
    for name, value in (("elements", elements), ("chunks", chunks),
                        ("max_group_chunks", max_group_chunks)):
        if type(value) is not int:
            raise TypeError(f"{name} must be an integer")
    if elements < 0 or chunks < 0 or max_group_chunks < 1:
        raise ValueError("invalid chunk geometry")
    if (elements == 0) != (chunks == 0) or chunks > elements:
        raise ValueError("nonempty chunks must partition nonempty elements")
    if max_group_elements is not None:
        if type(max_group_elements) is not int:
            raise TypeError("max_group_elements must be an integer")
        if max_group_elements < 1:
            raise ValueError("max_group_elements must be positive")
        if chunks and (elements + chunks - 1) // chunks > max_group_elements:
            raise ValueError("one logical chunk exceeds the element limit")
    groups = []
    first = 0
    while first < chunks:
        begin = first * elements // chunks
        stop = min(chunks, first + max_group_chunks)
        if max_group_elements is not None:
            # floor(stop * elements / chunks) <= begin + limit, avoiding a
            # scan over potentially large numbers of logical chunks.
            allowed = ((begin + max_group_elements + 1) * chunks - 1) // elements
            stop = min(stop, allowed)
        assert stop > first
        groups.append(ChunkRange(first, stop, begin, stop * elements // chunks))
        first = stop
    return tuple(groups)


class ChunkedTransfer:
    """Own persistent notifications until an explicit complete/close.

    The factory returns the existing native StreamNotification interface.
    Callbacks are retained while work is in flight to retain captured buffers.
    Stream owners are retained by those notifications. Close on the creating
    thread, preferably through a context manager, before releasing stream owners.
    """

    def __init__(self, elements, chunks, notification_factory, *,
                 max_group_chunks=1, max_group_elements=None, track_completion=False):
        self._track_completion = bool(track_completion)
        self._ranges = plan_chunks(elements, chunks,
                                  max_group_chunks=max_group_chunks,
                                  max_group_elements=max_group_elements)
        self._chunk_count = chunks
        self._owner = get_ident()
        self._state = "ready"
        self._callbacks = None
        self._notifications = []
        self._entries = []
        try:
            for region in self.ranges:
                notification = notification_factory()
                self._notifications.append(notification)
                bind = getattr(notification, "bind_submit", None)
                submit = bind() if bind is not None else notification.submit
                if not callable(submit):
                    raise TypeError("notification submit must be callable")
                record = notification.record_completion if self._track_completion else None
                self._entries.append((region, submit, record))
        except BaseException:
            self.close()
            raise

    @property
    def ranges(self):
        return self._ranges

    @property
    def chunk_count(self):
        return self._chunk_count

    @property
    def state(self):
        return self._state

    @property
    def group_ready(self):
        """Native CPU-published progress; complete() still owns drain/reuse."""
        self._check_owner()
        if not self._track_completion:
            raise RuntimeError("per-group completion tracking is disabled")
        if self._state in ("closed", "failed"):
            raise RuntimeError("progress unavailable after failure or close")
        return tuple(n.consumer_ready for n in self._notifications)

    @property
    def completion_timestamps_ns(self):
        """Native steady-clock timestamps for latency verification."""
        self._check_owner()
        if not self._track_completion or self._state in ("closed", "failed"):
            raise RuntimeError("completion timestamps unavailable")
        return tuple(n.completion_timestamp_ns for n in self._notifications)

    def _check_owner(self):
        if get_ident() != self._owner:
            raise RuntimeError("ChunkedTransfer belongs to another thread")

    def submit(self, produce, consume):
        self._check_owner()
        if self._state != "ready":
            raise RuntimeError("complete the previous transfer before reuse")
        if not callable(produce) or not callable(consume):
            raise TypeError("produce and consume must be callable")
        self._callbacks = (produce, consume)
        self._state = "in_flight"
        phase = None
        current = None
        try:
            if self._track_completion:
                for note in self._notifications: note.reset_completion()
            for region, current, record in self._entries:
                phase = "producing"
                produce(region)
                phase = "notifying"
                current()
                phase = "consuming"
                consume(region)
                if record is not None:
                    phase = "recording_completion"
                    record()
        except BaseException:
            self._state = "failed"
            # A producer may enqueue work before raising. Join that work to
            # the consumer before native close proves completion of both uses.
            if phase == "producing":
                try:
                    current()
                except BaseException:
                    self.close()
                    raise
            self.close()
            raise

    def complete(self):
        self._check_owner()
        if self._state == "ready":
            return
        if self._state != "in_flight":
            raise RuntimeError("only an in-flight transfer can complete")
        try:
            for notification in self._notifications:
                notification.complete()
        except BaseException:
            self._state = "failed"
            raise
        self._state = "ready"
        self._callbacks = None

    def close(self):
        self._check_owner()
        if self._state == "closed":
            return
        # Do not drop callbacks or native owners if a drain fails.
        self._state = "failed"
        for notification in self._notifications:
            notification.close()
        self._entries.clear()
        self._notifications.clear()
        self._callbacks = None
        self._state = "closed"

    def __enter__(self):
        self._check_owner()
        if self._state == "closed":
            raise RuntimeError("ChunkedTransfer is closed")
        return self

    def __exit__(self, *_):
        self.close()
