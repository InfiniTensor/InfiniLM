"""Exercise private last-token replay through the paged scheduler."""

import os
import unittest
from unittest.mock import patch

from infinilm.llm.request import InferenceRequest, RequestStatus, SamplingParams
from infinilm.llm.scheduler import Scheduler


def scheduler(enabled=True, **kwargs):
    with patch.dict(os.environ, {"BW_REPLAY_TAIL": "1" if enabled else "0"}):
        return Scheduler(block_size=16, num_blocks=64, max_batch_size=4, **kwargs)


def submit(engine, name, length=32, last=None):
    tokens = list(range(length))
    if last is not None:
        tokens[-1] = last
    req = InferenceRequest(
        request_id=name,
        prompt_token_ids=tokens,
        sampling_params=SamplingParams(max_tokens=8),
    )
    engine.add_request(req)
    return req


def seed(engine, length=32):
    req = submit(engine, "cold", length)
    engine.schedule()
    table = list(req.block_table)
    engine.commit_computed_tokens(req, length)
    req.status = RequestStatus.FINISHED
    engine.complete_requests([req])
    return table


class ReplayTailTest(unittest.TestCase):
    def test_idle_page_is_private_until_commit(self):
        for length in (16, 32, 64):
            with self.subTest(length=length):
                s = scheduler()
                pool = s.cache_manager
                table = seed(s, length)
                req = submit(s, "hot", length)
                s.schedule()
                self.assertEqual(req.block_table, table)
                self.assertEqual(req.slot_mapping, [(table[-1] + 1) * 16 - 1])
                self.assertEqual(req.num_local_cached_tokens, length - 1)
                self.assertEqual(req.num_computed_tokens, length - 1)
                self.assertEqual(req.num_cache_indexed_blocks, len(table) - 1)
                self.assertNotIn(req.block_hashes[-1], pool.hash_to_block_ids)
                self.assertEqual(pool.get_total_usable_blocks(), 64 - len(table))
                s.commit_computed_tokens(req, length)
                self.assertEqual(pool.hash_to_block_ids[req.block_hashes[-1]], {table[-1]})
                req.status = RequestStatus.FINISHED
                s.complete_requests([req])
                self.assertEqual(pool.get_total_usable_blocks(), 64)

    def test_concurrent_identical_prompts_have_distinct_writers(self):
        s = scheduler()
        seed(s)
        a = submit(s, "a")
        b = submit(s, "b")
        s.schedule()
        self.assertEqual(a.block_table[0], b.block_table[0])
        self.assertNotEqual(a.block_table[-1], b.block_table[-1])
        self.assertEqual(sorted([len(a.slot_mapping), len(b.slot_mapping)]), [1, 16])
        for req in (a, b):
            s.commit_computed_tokens(req, 32)
        self.assertEqual(len(s.cache_manager.hash_to_block_ids[a.block_hashes[-1]]), 2)

    def test_live_reader_prevents_replay(self):
        s = scheduler()
        table = seed(s)
        req = submit(s, "reader")
        pool = s.cache_manager
        pinned, _ = pool.get_computed_blocks(req.block_hashes, 32)
        self.assertEqual(pinned, table)
        s.schedule()
        self.assertNotEqual(req.block_table[-1], table[-1])
        self.assertEqual(len(req.slot_mapping), 16)
        with self.assertRaises(RuntimeError):
            pool.claim_cached_tail(table[-1], req.block_hashes[-1])
        pool.free_blocks(pinned)

    def test_cancel_before_forward_does_not_publish(self):
        s = scheduler()
        seed(s)
        req = submit(s, "cancel")
        s.schedule()
        req.mark_canceled()
        s.complete_requests([req])
        self.assertEqual(s.cache_manager.get_total_usable_blocks(), 64)
        self.assertNotIn(req.block_hashes[-1], s.cache_manager.hash_to_block_ids)
        retry = submit(s, "retry")
        s.schedule()
        self.assertEqual(retry.num_local_cached_tokens, 16)

    def test_deferred_request_does_not_withdraw_hash(self):
        s = scheduler()
        table = seed(s)
        req = submit(s, "deferred")
        with patch.object(s, "can_accept_request", return_value=False):
            self.assertIsNone(s.schedule())
        self.assertEqual(s.cache_manager.get_total_usable_blocks(), 64)
        self.assertEqual(s.cache_manager.idle_cached_block(req.block_hashes[-1]), table[-1])
        s.schedule()
        self.assertEqual(req.num_local_cached_tokens, 31)

    def test_hash_change_before_claim_is_rejected(self):
        s = scheduler()
        table = seed(s)
        with self.assertRaises(RuntimeError):
            s.cache_manager.claim_cached_tail(table[-1], b"stale")
        self.assertEqual(s.cache_manager.get_total_usable_blocks(), 64)

    def test_normal_prefill_fallback(self):
        for length, last, enabled, opts, cached in (
            (32, 999, True, {}, 16),
            (33, None, True, {}, 32),
            (80, None, True, {}, 64),
            (32, None, False, {}, 16),
            (32, None, True, {"enable_prefix_caching": False}, 0),
            (32, None, True, {"chunked_prefill_size": 32}, 16),
        ):
            with self.subTest(length=length, last=last, enabled=enabled, opts=opts):
                s = scheduler(enabled, **opts)
                seed(s, length)
                req = submit(s, "retry", length, last)
                s.schedule()
                self.assertEqual(req.num_local_cached_tokens, cached)
                self.assertEqual(len(req.slot_mapping), length - cached)


if __name__ == "__main__":
    unittest.main()
