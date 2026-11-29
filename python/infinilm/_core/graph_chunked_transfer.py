"""Reusable, owner-thread graph pipeline with explicit backend ownership.

The backend owns capture, stream dependencies, progress and native graph handles.
Callbacks enqueue independent adjacent ranges, and must be capture-safe. Group
completion conservatively publishes every logical chunk in that group; it does
not claim an earlier per-element completion time. No torch dependency here.
"""
from threading import get_ident
from .chunked_transfer import plan_chunks


class GraphChunkedTransfer:
    def __init__(self, elements, chunks, backend, *, max_group_chunks=1,
                 max_group_elements=None):
        self._ranges = plan_chunks(elements, chunks, max_group_chunks=max_group_chunks,
                                  max_group_elements=max_group_elements)
        self._chunks = chunks
        self._owner = get_ident()
        self._backend = backend
        self._callbacks = None
        self._state = 'new'

    @property
    def ranges(self):
        return self._ranges

    @property
    def state(self):
        return self._state

    def _check(self):
        if get_ident() != self._owner:
            raise RuntimeError('GraphChunkedTransfer belongs to another thread')

    def capture(self, produce, consume):
        self._check()
        if self._state != 'new':
            raise RuntimeError('capture is allowed exactly once')
        if not callable(produce) or not callable(consume):
            raise TypeError('produce and consume must be callable')
        self._callbacks = (produce, consume)
        self._state = 'capturing'
        try:
            if self.ranges:
                self._backend.begin(len(self.ranges))
                for index, region in enumerate(self.ranges):
                    produce(region)
                    self._backend.handoff(index)
                    consume(region)
                    self._backend.record_completion(index)
                self._backend.end()
            self._state = 'ready'
        except BaseException:
            self._state = 'failed'
            # Abort must invalidate capture before native graph/progress release.
            # On cleanup failure retain backend and callbacks for explicit retry.
            self._backend.abort()
            self.close()
            raise

    def replay(self):
        self._check()
        if self._state != 'ready':
            raise RuntimeError('complete the previous replay before reuse')
        self._state = 'in_flight'
        try:
            if self.ranges:
                self._backend.reset_completion()
                self._backend.launch()
        except BaseException:
            self._state = 'failed'
            raise

    @property
    def group_ready(self):
        self._check()
        if self._state not in ('ready', 'in_flight'):
            raise RuntimeError('completion unavailable in this state')
        return tuple(self._backend.ready(i) for i in range(len(self.ranges)))

    @property
    def chunk_ready(self):
        return tuple(ready for region, ready in zip(self.ranges, self.group_ready)
                     for _ in range(region.first_chunk, region.stop_chunk))

    @property
    def completion_timestamps_ns(self):
        self._check()
        if self._state not in ('ready', 'in_flight'):
            raise RuntimeError('completion unavailable in this state')
        return tuple(self._backend.timestamp(i) for i in range(len(self.ranges)))

    @property
    def chunk_completion_timestamps_ns(self):
        return tuple(stamp for region, stamp in zip(self.ranges, self.completion_timestamps_ns)
                     for _ in range(region.first_chunk, region.stop_chunk))

    def complete(self):
        self._check()
        if self._state == 'ready':
            return
        if self._state != 'in_flight':
            raise RuntimeError('only an in-flight replay can complete')
        try:
            if self.ranges:
                self._backend.complete()
        except BaseException:
            self._state = 'failed'
            raise
        self._state = 'ready'

    def close(self):
        self._check()
        if self._state == 'closed':
            return
        if self._state == 'capturing':
            raise RuntimeError('cannot close inside a capture callback')
        self._state = 'failed'
        # Backend drains first, destroys graph references next, frees progress
        # last. Only after success release callbacks retaining captured buffers.
        self._backend.close()
        self._callbacks = None
        self._state = 'closed'

    def cancel(self):
        """Drain and close; this does not preempt already submitted GPU work."""
        self.close()

    def __enter__(self):
        self._check()
        if self._state == 'closed':
            raise RuntimeError('GraphChunkedTransfer is closed')
        return self

    def __exit__(self, *_):
        self.close()
