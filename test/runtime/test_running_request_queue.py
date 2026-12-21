"""Admission ordering in the paged decode queue."""

import queue
import unittest
from types import SimpleNamespace

from infinilm.llm.priority_request_queue import RunningRequestQueue


class RunningRequestQueueTest(unittest.TestCase):
    def setUp(self):
        self.running = RunningRequestQueue()
        self.q = self.running.sync_q

    def enqueue(self, *ids):
        for key in ids:
            self.q.put_nowait(SimpleNamespace(request_id=key))

    def pop(self):
        req = self.q.get_nowait()
        self.q.task_done()
        return req.request_id

    def test_stable_ties_and_missing_admissions(self):
        self.enqueue("later", "b", "a", "c", "unknown")
        self.assertEqual(self.running.order_for_decode({"c": 0, "a": 1, "b": 1}), 5)
        self.assertEqual(
            [self.pop() for _ in range(5)], ["c", "b", "a", "later", "unknown"]
        )
        self.assertEqual(self.q.unfinished_tasks, 0)

    def test_partial_batch_and_updated_priorities(self):
        self.enqueue("a", "b", "c")
        self.assertEqual(self.running.order_for_decode({"b": 1}), 3)
        self.assertEqual(self.pop(), "b")
        self.enqueue("b")
        self.assertEqual(self.running.order_for_decode({"c": 2, "a": 3}), 3)
        self.assertEqual([self.pop() for _ in range(3)], ["c", "a", "b"])
        self.assertEqual(self.q.unfinished_tasks, 0)

    def test_empty_and_single(self):
        self.assertEqual(self.running.order_for_decode({}), 0)
        with self.assertRaises(queue.Empty):
            self.q.get_nowait()
        self.enqueue("a")
        self.assertEqual(self.running.order_for_decode({}), 1)
        self.assertEqual(self.pop(), "a")

    def test_repeated_ordering_preserves_duplicate_objects_for_owner_check(self):
        req = SimpleNamespace(request_id="a")
        self.q.put_nowait(req)
        self.q.put_nowait(req)
        for _ in range(3):
            self.assertEqual(self.running.order_for_decode({"a": 1}), 2)
        self.assertIs(self.q.get_nowait(), req)
        self.assertIs(self.q.get_nowait(), req)
