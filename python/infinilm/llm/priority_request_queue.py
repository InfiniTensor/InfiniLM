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

    def reorder_for_decode(self, priorities):
        """Refresh priorities while preserving the scheduler's stable tie order."""
        with self._sync_mutex:
            if not self._queue:
                return
            # Previously the scheduler popped the heap, stably sorted by decode
            # priority, then enqueued every request again. The old heap keys
            # break ties in that sort. No queue space or task count changes.
            missing = float("inf")
            ordered = sorted(
                self._queue,
                key=lambda item: (
                    priorities.get(item[2].request_id, missing),
                    item[0],
                    item[1],
                ),
            )
            entries = [(r.priority, next(self._sequence), r) for _, _, r in ordered]
            if any(type(priority) is not int for priority, _, _ in entries):
                raise ValueError("request priority must be an integer")
            heapq.heapify(entries)
            self._queue = entries

    def snapshot(self):
        """Return each queued request once, without consuming or re-enqueueing."""
        with self._sync_mutex:
            return tuple(entry[2] for entry in self._queue)

    def peek_priority(self):
        """Inspect the next enqueue-time priority without changing queue state."""
        with self._sync_mutex:
            return self._queue[0][0] if self._queue else None
