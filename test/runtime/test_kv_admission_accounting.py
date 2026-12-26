"""Regression tests for non-chunked KV-cache admission accounting (no GPU required)."""

import unittest

from infinilm.llm.request import InferenceRequest, RequestStatus, SamplingParams
from infinilm.llm.scheduler import Scheduler

BLOCK_SIZE = 16


def _make_scheduler(**kwargs):
    defaults = dict(
        max_batch_size=4,
        num_blocks=64,
        block_size=BLOCK_SIZE,
        max_num_batched_tokens=8192,
        enable_prefix_caching=False,
    )
    defaults.update(kwargs)
    return Scheduler(**defaults)


def _make_request(req_id, prompt_len, max_tokens=8, prefix_caching=False, seed=1000):
    req = InferenceRequest(
        request_id=req_id,
        prompt_token_ids=list(range(seed, seed + prompt_len)),
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )
    req.initialize_block_hashes(BLOCK_SIZE, prefix_caching)
    return req


def _run_scheduler(scheduler, requests, limit=400):
    """Drive the scheduler loop until every request completes."""
    for _ in range(limit):
        out = scheduler.schedule()
        if out is None:
            return False
        num_decode = out.num_decode_requests or 0
        for idx, req in enumerate(out.scheduled_requests):
            is_prefill_row = out.is_prefill and idx >= num_decode
            if is_prefill_row:
                req.num_computed_tokens = req.get_prompt_length()
                scheduler.commit_computed_tokens(req, req.num_computed_tokens)
            req.append_generated_token_id(42)
            if req.get_num_generated_tokens() >= req.sampling_params.max_tokens:
                req.status = RequestStatus.FINISHED
            scheduler.complete_requests([req])
        if all(req.is_finished() for req in requests):
            return True
    return False


def _blocks_held(scheduler):
    return sum(
        1
        for bid in scheduler.cache_manager.used_block_ids
        if scheduler.cache_manager.blocks[bid].ref_count > 0
    )


class _StubConnector:
    """Minimal KV connector that routes selected requests through remote KV."""

    def __init__(self, remote_ids, delay_free_ids=()):
        self.remote_ids = set(remote_ids)
        self.delay_free_ids = set(delay_free_ids)

    def get_num_new_matched_tokens(self, req, local_tokens):
        if req.request_id in self.remote_ids:
            return req.get_prompt_length() - 1, True
        return 0, False

    def update_state_after_alloc(self, req, block_table, ext_tokens, block_size):
        pass

    def build_connector_meta(self):
        return None

    def request_finished(self, req, block_table, block_size):
        return req.request_id in self.delay_free_ids, None


class NonChunkedKvAdmissionTest(unittest.TestCase):
    """Verify `can_accept_request` accounts for already-allocated KV blocks."""

    def test_same_batch_prefills_do_not_over_admit_in_default_mode(self):
        # Four requests each require 15 prompt + 2 decode = 17 blocks (68 > 64).
        # Admitting all four in one prefill batch exhausts the pool during decode.
        scheduler = _make_scheduler(max_batch_size=4, num_blocks=64)
        requests = [_make_request(f"r{i}", 240, max_tokens=32) for i in range(4)]
        for req in requests:
            scheduler.add_request(req)

        self.assertTrue(_run_scheduler(scheduler, requests))
        for req in requests:
            self.assertEqual(req.get_num_generated_tokens(), 32)
        self.assertEqual(_blocks_held(scheduler), 0)

    def test_mixed_batching_counts_active_decode_blocks(self):
        # Request `ra` leaves `running_queue` for the mixed batch before `rb` is
        # checked; `ra` (34 blocks) + `rb` (34 blocks) = 68 > 64 must defer `rb`.
        scheduler = _make_scheduler(
            max_batch_size=4, num_blocks=64, enable_mixed_batching=True
        )
        ra = _make_request("ra", 480, max_tokens=64)
        scheduler.add_request(ra)
        out = scheduler.schedule()
        self.assertEqual(out.scheduled_requests, [ra])
        ra.num_computed_tokens = ra.get_prompt_length()
        ra.append_generated_token_id(42)
        scheduler.complete_requests([ra])

        rb = _make_request("rb", 480, max_tokens=64)
        scheduler.add_request(rb)

        self.assertTrue(_run_scheduler(scheduler, [ra, rb]))
        self.assertEqual(ra.get_num_generated_tokens(), 64)
        self.assertEqual(rb.get_num_generated_tokens(), 64)
        self.assertEqual(_blocks_held(scheduler), 0)

    def test_prefix_cached_unshared_blocks_are_counted_at_admission(self):
        # Seed 20 prefix blocks, then release them into `_evictable`.
        scheduler = _make_scheduler(
            max_batch_size=4, num_blocks=32, enable_prefix_caching=True
        )
        seed = _make_request("seed", 320, max_tokens=1, prefix_caching=True)
        scheduler.add_request(seed)
        self.assertTrue(_run_scheduler(scheduler, [seed]))
        self.assertEqual(_blocks_held(scheduler), 0)

        # Request `r_hit` pins 19 cached blocks and needs 5 more (24 total);
        # `r_other` needs 12 blocks (24 + 12 = 36 > 32), so both cannot be
        # co-admitted.
        r_hit = _make_request("r_hit", 320, max_tokens=64, prefix_caching=True)
        r_other = _make_request(
            "r_other", 128, max_tokens=64, prefix_caching=True, seed=5000
        )
        scheduler.add_request(r_hit)
        scheduler.add_request(r_other)

        self.assertTrue(_run_scheduler(scheduler, [r_hit, r_other]))
        self.assertEqual(r_hit.get_num_generated_tokens(), 64)
        self.assertEqual(r_other.get_num_generated_tokens(), 64)
        self.assertEqual(_blocks_held(scheduler), 0)

    def test_shared_active_prefix_blocks_are_not_double_counted(self):
        # Two requests share 16 prefix blocks and each need 2 private blocks
        # (1 tail prompt + 1 decode): physical peak is 16 + 2 + 2 = 20 <= 24.
        scheduler = _make_scheduler(
            max_batch_size=4, num_blocks=28, enable_prefix_caching=True
        )
        shared = list(range(1000, 1000 + 256))
        r1 = InferenceRequest(
            request_id="r1",
            prompt_token_ids=shared + [2001],
            sampling_params=SamplingParams(max_tokens=16),
        )
        r1.initialize_block_hashes(BLOCK_SIZE, True)
        scheduler.add_request(r1)
        out = scheduler.schedule()
        self.assertEqual(out.scheduled_requests, [r1])
        r1.num_computed_tokens = r1.get_prompt_length()
        scheduler.commit_computed_tokens(r1, r1.num_computed_tokens)
        r1.append_generated_token_id(42)
        scheduler.complete_requests([r1])

        r2 = InferenceRequest(
            request_id="r2",
            prompt_token_ids=shared + [3001],
            sampling_params=SamplingParams(max_tokens=16),
        )
        r2.initialize_block_hashes(BLOCK_SIZE, True)
        scheduler.add_request(r2)
        out2 = scheduler.schedule()
        self.assertTrue(out2.is_prefill)
        self.assertEqual(out2.scheduled_requests, [r2])
        r2.num_computed_tokens = r2.get_prompt_length()
        scheduler.commit_computed_tokens(r2, r2.num_computed_tokens)
        r2.append_generated_token_id(42)
        scheduler.complete_requests([r2])

        self.assertTrue(_run_scheduler(scheduler, [r1, r2]))
        self.assertEqual(_blocks_held(scheduler), 0)

    def test_remote_kv_and_pending_free_blocks_count_against_admission(self):
        # Request `r_remote` holds 16 prompt blocks plus 2 pending decode
        # blocks; with `num_blocks=32` and `_kv_admission_reserve_blocks=4`,
        # `r_local` needing 16 blocks exceeds the remaining usable budget
        # (`16 - 4 = 12`).
        connector = _StubConnector(remote_ids={"r_remote"})
        scheduler = _make_scheduler(
            max_batch_size=4, num_blocks=32, connector=connector
        )
        r_remote = _make_request("r_remote", 256, max_tokens=32)
        r_local = _make_request("r_local", 192, max_tokens=64)
        scheduler.add_request(r_remote)
        scheduler.schedule()
        self.assertEqual(scheduler.cache_manager.get_total_usable_blocks(), 16)
        self.assertFalse(scheduler.can_accept_request(r_local, 0, 0))

        # Canceling `r_remote` moves its 16 blocks to `pending_free_blocks`,
        # which remain pinned and must still cap admission at `16 - 4 = 12`
        # blocks.
        r_remote.mark_canceled()
        scheduler.complete_requests([r_remote])
        self.assertIn("r_remote", scheduler.pending_free_blocks)
        self.assertEqual(scheduler.cache_manager.get_total_usable_blocks(), 16)
        r_fit = _make_request("r_fit", 128, max_tokens=64)
        r_over = _make_request("r_over", 144, max_tokens=64)
        self.assertTrue(scheduler.can_accept_request(r_fit, 0, 0))
        self.assertFalse(scheduler.can_accept_request(r_over, 0, 0))
        self.assertFalse(scheduler.can_accept_request(r_local, 0, 0))

    def test_retried_remote_kv_waiting_request_reserves_decode_blocks(self):
        # A remote-KV request that fails transfer with partial
        # `num_computed_tokens > 0` returns to `waiting_queue` while keeping
        # its prompt `block_table`. Subsequent admissions must reserve both its
        # pinned prompt blocks and its remaining decode blocks.
        connector = _StubConnector(remote_ids={"r_retry"})
        scheduler = _make_scheduler(
            max_batch_size=4, num_blocks=12, connector=connector
        )
        r_retry = _make_request("r_retry", 64, max_tokens=64)
        scheduler.add_request(r_retry)
        scheduler.schedule()
        self.assertIn("r_retry", scheduler.remote_kv_requests)
        self.assertEqual(len(r_retry.block_table), 4)

        # Simulate a failed receive that preserves the first 32 computed tokens
        # (2 blocks) so `update_waiting_for_remote_kv()` keeps `block_table`
        # allocated and re-queues `r_retry` into `waiting_queue`.
        r_retry.num_computed_tokens = 32
        scheduler.failed_receiving_kv_req_ids.add("r_retry")
        scheduler.schedule()
        self.assertEqual(scheduler.pending_kv_decode_blocks, 0)
        self.assertFalse(r_retry.chunked_prefill_pending)
        self.assertEqual(len(r_retry.block_table), 4)
        self.assertEqual(scheduler.cache_manager.get_total_usable_blocks(), 8)

        # Request `r_retry` holds 4 prompt blocks and still needs 4 decode
        # blocks (8 total), leaving exactly 4 usable blocks out of 12.
        r_fit = _make_request("r_fit", 32, max_tokens=32)
        r_over = _make_request("r_over", 48, max_tokens=32)
        self.assertTrue(scheduler.can_accept_request(r_fit, 0, 0))
        self.assertFalse(scheduler.can_accept_request(r_over, 0, 0))

        # Both `r_retry` and `r_fit` must complete cleanly with zero leaked
        # blocks.
        scheduler.add_request(r_fit)
        self.assertTrue(_run_scheduler(scheduler, [r_retry, r_fit]))
        self.assertEqual(r_retry.get_num_generated_tokens(), 64)
        self.assertEqual(r_fit.get_num_generated_tokens(), 32)
        self.assertEqual(_blocks_held(scheduler), 0)

    def test_exact_fit_without_reserve_is_still_admitted(self):
        # Setting `num_blocks=12 < 4 * max_batch_size` sets
        # `_kv_admission_reserve_blocks` to 0; two 6-block requests must both
        # be admitted in one batch.
        scheduler = _make_scheduler(max_batch_size=4, num_blocks=12)
        r1 = _make_request("r1", 64, max_tokens=32)
        r2 = _make_request("r2", 64, max_tokens=32)
        r3 = _make_request("r3", 16, max_tokens=16)
        scheduler.add_request(r1)
        scheduler.add_request(r2)
        scheduler.add_request(r3)

        out = scheduler.schedule()
        self.assertTrue(out.is_prefill)
        self.assertEqual([r.request_id for r in out.scheduled_requests], ["r1", "r2"])
        for req in out.scheduled_requests:
            req.num_computed_tokens = req.get_prompt_length()
            req.append_generated_token_id(42)
            scheduler.complete_requests([req])

        self.assertTrue(_run_scheduler(scheduler, [r1, r2, r3]))
        self.assertEqual(_blocks_held(scheduler), 0)

    def test_paused_running_request_blocks_are_counted_once(self):
        # A paused running request holds 1 prompt block and needs 2 more decode
        # blocks (3 total). Counting its already-allocated block via
        # `get_total_usable_blocks()` plus its 2 remaining blocks must prevent
        # over-admission without double-counting the allocated block.
        scheduler = _make_scheduler(max_batch_size=2, num_blocks=6)
        paused = _make_request("paused", 16, max_tokens=32)
        paused.block_table, _ = scheduler.cache_manager.allocate_slots(16)
        paused.num_blocks = len(paused.block_table)
        scheduler._paused_running_requests.append(paused)

        # Request `fit` needs 3 blocks (1 + 2 + 3 == 6), while `too_big` needs
        # 4 blocks (1 + 2 + 4 == 7 > 6).
        fit = _make_request("fit", 32, max_tokens=16)
        too_big = _make_request("too_big", 32, max_tokens=32)
        self.assertTrue(scheduler.can_accept_request(fit, 0, 0))
        self.assertFalse(scheduler.can_accept_request(too_big, 0, 0))

        scheduler.cache_manager.free_blocks(paused.block_table)
        scheduler._paused_running_requests.clear()
        self.assertEqual(_blocks_held(scheduler), 0)


if __name__ == "__main__":
    unittest.main()
