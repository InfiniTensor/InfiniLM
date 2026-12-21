"""Thread-safe request queue with stable priority and non-destructive inspection."""

import heapq
import itertools

import janus


class PriorityRequestQueue(janus.Queue):
    """Lower integer priorities run first; equal priorities keep enqueue order.

    A priority is captured on enqueue. Changing a request already in the queue
    does not retroactively reorder it. All Janus hooks run under its mutex.
    """

    def _init(self, maxsize):
        self._queue = []
        self._sequence = itertools.count()

    def _put(self, request):
        priority = request.priority
        if type(priority) is not int:
            raise ValueError("request priority must be an integer")
        heapq.heappush(self._queue, (priority, next(self._sequence), request))

    def _get(self):
        return heapq.heappop(self._queue)[2]

    def snapshot(self):
        """Return each queued request once, without consuming or re-enqueueing."""
        with self._sync_mutex:
            return tuple(entry[2] for entry in self._queue)

    def peek_priority(self):
        """Inspect the next enqueue-time priority without changing queue state."""
        with self._sync_mutex:
            return self._queue[0][0] if self._queue else None


class RunningRequestQueue(janus.Queue):
    """FIFO between steps, with stable admission order for the next decode."""

    def order_for_decode(self, priorities: dict[str, int]) -> int:
        # Reorder under the Janus lock so observers cannot see a drained
        # queue. Only actual dequeues should change the queue's accounting.
        with self._sync_mutex:
            size = len(self._queue)
            if size > 1:
                missing = float("inf")
                ordered = sorted(
                    self._queue,
                    key=lambda req: priorities.get(req.request_id, missing),
                )
                self._queue.clear()
                self._queue.extend(ordered)
            return size
