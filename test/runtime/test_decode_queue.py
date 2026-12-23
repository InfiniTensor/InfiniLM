"""Check decode order and queue state against the drain/sort/requeue policy."""

import random
from types import SimpleNamespace

import pytest
from infinilm.llm.priority_request_queue import PriorityRequestQueue


def test_decode_order_matches_requeue():
    rng = random.Random(901)
    for count in (0, 1, 3, 8, 16, 33):
        for _ in range(60):
            q = PriorityRequestQueue()
            pending = []
            ranks = {}
            for i in range(count):
                req = SimpleNamespace(request_id=str(i), priority=rng.randrange(-2, 3))
                pending.append((req.priority, i, req))
                q.sync_q.put_nowait(req)
                if rng.randrange(2):
                    ranks[str(i)] = rng.randrange(4)
                if rng.randrange(4) == 0:
                    req.priority = rng.randrange(-2, 3)
            old = [item[2] for item in sorted(pending)]
            old.sort(key=lambda r: ranks.get(r.request_id, float("inf")))
            old.sort(key=lambda r: r.priority)
            q.reorder_for_decode(ranks)
            extra = SimpleNamespace(request_id="late", priority=0)
            q.sync_q.put_nowait(extra)
            expected = sorted(old + [extra], key=lambda r: r.priority)
            for req in expected:
                assert q.peek_priority() == req.priority
                assert q.sync_q.get_nowait() is req
                q.sync_q.task_done()
            assert q.sync_q.unfinished_tasks == 0


def test_reorder_validation_keeps_requests():
    q = PriorityRequestQueue()
    req = SimpleNamespace(request_id="a", priority=0)
    q.sync_q.put_nowait(req)
    req.priority = None
    with pytest.raises(ValueError):
        q.reorder_for_decode({})
    assert q.sync_q.get_nowait() is req
