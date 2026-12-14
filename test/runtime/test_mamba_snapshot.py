"""Unit tests for mamba state snapshot pool and scheduler wiring.

The snapshot pool maps prefix block hashes to slots; slots are device
tail-row indexes only after the scheduler's slot -> row conversion. A
fake copier records (src, dst) row pairs so the tests can assert the
engine sees the reserved tail rows, not raw slots (that conversion bug
overwrote live request rows and eventually the zero-state row).
"""

import unittest
from unittest import mock

from infinilm.llm.mamba_snapshot_pool import (
    MambaSnapshotManager,
    MambaSnapshotPool,
    model_supports_state_snapshots,
)
from infinilm.llm.scheduler import Scheduler

H1 = ("h1", 0, (1,))
H2 = ("h2", 1, (2,))


def make_manager(num_blocks=16, num_slots=None, **kw):
    """Manager over a real MambaCacheManager with a recording copier."""
    from infinilm.llm.mamba_snapshot_pool import MambaCacheManager

    pool = MambaCacheManager(num_blocks, reserved_tail_rows=num_blocks - 2)
    copies = []
    mgr = MambaSnapshotManager.create(
        pool,
        enabled=True,
        supports_snapshots=True,
        copy_rows=lambda src, dst: copies.append((src, dst)),
        num_slots=num_slots if num_slots is not None else num_blocks - 2,
        block_size=16,
        **kw,
    )
    return mgr, pool, copies


def make_snapshot_scheduler(num_blocks=16, **kwargs):
    s = Scheduler(
        max_batch_size=4,
        num_blocks=64,
        block_size=16,
        max_num_batched_tokens=8192,
        enable_prefix_caching=True,
        has_mamba_cache=True,
        has_linear_attention_layers=True,
        num_mamba_cache_blocks=num_blocks,
        **kwargs,
    )
    copies = []

    def copier(src_row, dst_row):
        copies.append((src_row, dst_row))

    s.mamba_state_copier = copier
    return s, copies


class TestSnapshotPool(unittest.TestCase):
    def test_save_restore_roundtrip(self):
        pool = MambaSnapshotPool(2)
        slot = pool.save(H1, lambda slot: None)
        self.assertIn(slot, (0, 1))  # free-slot stack; order is unspecified
        self.assertTrue(pool.has_snapshot(H1))
        self.assertFalse(pool.has_snapshot(H2))
        used = pool.restore(H1, lambda slot: None)
        self.assertEqual(used, slot)  # restore returns the saved slot
        self.assertIsNone(pool.restore(H2, lambda slot: None))

    def test_first_hash_wins_and_pool_full(self):
        pool = MambaSnapshotPool(1)
        self.assertEqual(pool.save(H1, lambda slot: None), 0)
        # same hash: no new snapshot
        self.assertIsNone(pool.save(H1, lambda slot: None))
        # pool full
        self.assertIsNone(pool.save(H2, lambda slot: None))

    def test_evict_frees_slot(self):
        pool = MambaSnapshotPool(1)
        pool.save(H1, lambda slot: None)
        self.assertEqual(pool.evict_for_hash(H1), 0)
        self.assertFalse(pool.has_snapshot(H1))
        self.assertEqual(pool.get_num_free_slots(), 1)
        self.assertIsNone(pool.evict_for_hash(H1))
        # slot reusable after eviction
        self.assertEqual(pool.save(H2, lambda slot: None), 0)

    def test_save_rolls_back_slot_on_copy_failure(self):
        pool = MambaSnapshotPool(1)

        def boom(slot):
            raise RuntimeError("copy failed")

        with self.assertRaises(RuntimeError):
            pool.save(H1, boom)
        self.assertEqual(pool.get_num_free_slots(), 1)
        self.assertFalse(pool.has_snapshot(H1))


class TestSchedulerSnapshotRows(unittest.TestCase):
    def test_manager_converts_slot_to_tail_row(self):
        """The load-bearing regression: slots must hit the reserved tail
        rows [num_blocks - reserved, num_blocks), never request rows or
        the zero-state row."""
        s, copies = make_snapshot_scheduler(num_blocks=16)
        mgr = s.mamba_cache_manager
        base = mgr.num_blocks - mgr.reserved_tail_rows
        row = mgr.allocate()
        self.assertEqual(row, 1)  # first request row

        class _Req:
            mamba_cache_index = row

        req = _Req()
        # 256-token prompt builds a 16-hash chain; a save at token 256
        # lands in tail row base + 0 (first slot).
        req_hashes = _make_request("h", 256, prefix_caching=True).block_hashes
        self.assertEqual(len(req_hashes), 16)
        s.mamba_snapshot_pool.save_at_boundary(req, 256, req_hashes)
        # Free slots are a LIFO stack, so the first save takes the highest
        # slot; whatever slot it took, the destination must be a tail row.
        self.assertEqual(len(copies), 1)
        src_row, dst_row = copies[0]
        self.assertEqual(src_row, 1)
        self.assertGreaterEqual(dst_row, base)
        self.assertLess(dst_row, mgr.num_blocks)

        copies.clear()
        saved_hash = req_hashes[15]
        self.assertTrue(s.mamba_snapshot_pool.has_snapshot(saved_hash))
        self.assertTrue(s.mamba_snapshot_pool.restore_into(saved_hash, req))
        self.assertEqual(copies, [(dst_row, row)])  # tail -> row

    def test_snapshot_writes_never_touch_request_rows(self):
        """Across a full pool, every save destination lands in the tail
        reserved rows; request rows [1, num_blocks - reserved) are never
        a destination and row 0 (zero state) is never written."""
        s, copies = make_snapshot_scheduler(num_blocks=16)
        mgr = s.mamba_cache_manager
        base = mgr.num_blocks - mgr.reserved_tail_rows
        request_row = mgr.allocate()

        class _Req:
            mamba_cache_index = request_row

        req = _Req()
        slots = mgr.reserved_tail_rows
        hashes = _make_request("r", 16 * (slots + 1), prefix_caching=True).block_hashes
        for slot in range(slots):
            s.mamba_snapshot_pool.save_at_boundary(req, (slot + 1) * 16, hashes)
        dst_rows = {dst for _, dst in copies}
        self.assertEqual(dst_rows, set(range(base, mgr.num_blocks)))  # tail only
        self.assertNotIn(0, dst_rows)  # zero-state row untouched
        self.assertNotIn(request_row, dst_rows)

    def test_multimodal_request_never_snapshots(self):
        """A hash-disabled (multimodal) request must not crash the commit
        path: the boundary exceeds its empty hash chain, so snapshotting
        is skipped instead of raising IndexError."""
        s, copies = make_snapshot_scheduler(num_blocks=16)
        req = _make_request("mm", 64, prefix_caching=False)  # hashes stay []
        req.mamba_cache_index = s.mamba_cache_manager.allocate()
        # 64 tokens == 4 aligned boundaries; previously IndexError
        s._maybe_snapshot_mamba_state(req, 64)
        self.assertEqual(copies, [])
        self.assertEqual(s.mamba_snapshot_pool.saves, 0)

    def test_aligned_boundary_snapshots_once(self):
        s, copies = make_snapshot_scheduler(num_blocks=16)
        req = _make_request("a", 64, prefix_caching=True)
        req.mamba_cache_index = s.mamba_cache_manager.allocate()
        s._maybe_snapshot_mamba_state(req, 64)  # aligned: snapshot taken
        self.assertEqual(len(copies), 1)
        self.assertEqual(s.mamba_snapshot_pool.saves, 1)
        # unaligned commit: nothing new
        s._maybe_snapshot_mamba_state(req, 70)
        self.assertEqual(len(copies), 1)
        # duplicate hash: first wins
        s._maybe_snapshot_mamba_state(req, 64)
        self.assertEqual(len(copies), 1)


def _make_request(req_id, prompt_len, max_tokens=8, prefix_caching=False):
    from infinilm.llm.request import InferenceRequest
    from infinilm.llm.sampling_params import SamplingParams

    req = InferenceRequest(
        request_id=req_id,
        prompt_token_ids=list(range(1000, 1000 + prompt_len)),
        sampling_params=SamplingParams(max_tokens=max_tokens),
    )
    req.initialize_block_hashes(16, prefix_caching)
    return req


class TestRequestBudget(unittest.TestCase):
    def test_check_request_budget_reads_engine_attr(self):
        from infinilm.llm.llm import LLMEngine

        engine = mock.MagicMock(spec=LLMEngine)
        engine._max_request_tokens = 100
        # direct function body exercise via a tiny shim
        LLMEngine.check_request_budget(engine, 60, 30)  # 90 <= 100: passes
        with self.assertRaises(ValueError):
            LLMEngine.check_request_budget(engine, 80, 30)  # 110 > 100

    def test_async_engine_wires_budget_check_to_inner_engine(self):
        """The round-1 bug was wiring, not logic: the check lived on
        LLMEngine while AsyncLLMEngine read it from self. Lock the
        forwarding: AsyncLLMEngine.add_request must call
        self.engine.check_request_budget exactly once."""
        import inspect

        from infinilm.llm.llm import AsyncLLMEngine

        # Wiring assertion without driving the full add_request flow:
        # the async path must go through self.engine, not getattr(self, ...).
        src = inspect.getsource(AsyncLLMEngine.add_request)
        self.assertIn("self.engine.check_request_budget", src)
        self.assertNotIn("getattr(self,", src)

    def test_budget_wired_into_offline_generate(self):
        """The offline LLM.generate path must enforce the same budget via
        the inner engine (fail fast instead of hanging the loop)."""
        import inspect

        from infinilm.llm.llm import LLM

        src = inspect.getsource(LLM.generate)
        self.assertIn("check_request_budget", src)


class TestModelSupportsSnapshots(unittest.TestCase):
    def test_qwen3_next_style_layer_types(self):
        self.assertTrue(
            model_supports_state_snapshots(
                {"layer_types": ["full_attention", "linear_attention"]}
            )
        )

    def test_kimi_k3_kda_layers(self):
        # kimi_k3 synthesizes layer_types in C++; config.json only carries
        # linear_attn_config.kda_layers (round-2 bug #B).
        self.assertTrue(
            model_supports_state_snapshots(
                {"linear_attn_config": {"kda_layers": [2, 5]}}
            )
        )

    def test_pure_mamba_unsupported(self):
        self.assertFalse(model_supports_state_snapshots({"model_type": "mamba"}))

    def test_text_config_nesting(self):
        self.assertTrue(
            model_supports_state_snapshots(
                {"text_config": {"linear_attn_config": {"kda_layers": [1]}}}
            )
        )


class TestManagerCreate(unittest.TestCase):
    def test_disabled_yields_none(self):
        from infinilm.llm.mamba_snapshot_pool import MambaCacheManager

        pool = MambaCacheManager(16, reserved_tail_rows=14)
        self.assertIsNone(
            MambaSnapshotManager.create(
                pool,
                enabled=False,
                supports_snapshots=True,
                copy_rows=lambda s, d: None,
            )
        )
        self.assertIsNone(
            MambaSnapshotManager.create(
                pool,
                enabled=True,
                supports_snapshots=False,
                copy_rows=lambda s, d: None,
            )
        )

    def test_tiny_pool_clamps_to_zero(self):
        from infinilm.llm.mamba_snapshot_pool import MambaCacheManager

        pool = MambaCacheManager(2, reserved_tail_rows=0)
        self.assertIsNone(
            MambaSnapshotManager.create(
                pool,
                enabled=True,
                supports_snapshots=True,
                copy_rows=lambda s, d: None,
            )
        )

    def test_reservation_never_starves_request_rows(self):
        from infinilm.llm.mamba_snapshot_pool import MambaCacheManager

        pool = MambaCacheManager(8, reserved_tail_rows=6)
        mgr = MambaSnapshotManager.create(
            pool,
            enabled=True,
            supports_snapshots=True,
            copy_rows=lambda s, d: None,
            num_slots=32,  # demand more than the pool can hold
        )
        self.assertIsNotNone(mgr)
        self.assertEqual(mgr.reserved_rows, 6)  # 8 - 2
        self.assertEqual(pool.num_blocks - mgr.reserved_rows, 2)


class TestTruncateAndRestore(unittest.TestCase):
    def _hit_request(self, prompt_len=256):
        req = _make_request("t", prompt_len, prefix_caching=True)
        return req

    def test_unsupported_model_drops_hit(self):
        req = self._hit_request()
        # Unsupported model path: scheduler passes a None manager; the
        # truncation helper on None must degrade to "no reuse at all"
        # rather than crash (round-2 bug #A).
        s, _copies = make_snapshot_scheduler()
        s.mamba_snapshot_pool = None
        table, tokens = s._truncate_mamba_prefill_hit(req)
        self.assertEqual((table, tokens), ([], 0))

    def test_hit_truncated_to_snapshot_boundary(self):
        from infinilm.llm.cache_manager import BlockManager

        bm = BlockManager(64, 16)
        req = self._hit_request(256)
        # allocate + publish all 16 blocks under the request's hashes
        alloc = bm.allocate_slots(256, num_computed_tokens=0)
        self.assertIsNotNone(alloc)
        blocks, slot_mapping = alloc
        self.assertEqual(len(blocks), 16)
        bm.publish_computed_blocks(blocks, req.block_hashes, 0, 256)

        mgr, pool, copies = make_manager()
        row = pool.allocate()
        req.mamba_cache_index = row

        # snapshot only boundary 4 (token 64)
        class _SnapReq:
            mamba_cache_index = row

        mgr.save_at_boundary(_SnapReq(), 64, req.block_hashes)
        self.assertEqual(len(copies), 1)

        table, tokens = mgr.truncate_prefill_hit(req, bm)
        # hit shrinks from 16 blocks to the snapshotted boundary (4 blocks)
        self.assertEqual(len(table), 4)
        self.assertEqual(tokens, 64)

        # two-phase: restore after row allocation
        copies.clear()
        mgr.restore_hit(req, tokens)
        self.assertEqual(len(copies), 1)
        src_row, dst_row = copies[0]
        self.assertEqual(dst_row, row)
        self.assertGreaterEqual(src_row, mgr._base_row)

    def test_restore_miss_on_snapshotted_boundary_raises(self):
        mgr, pool, copies = make_manager()
        req = self._hit_request(64)
        req.mamba_cache_index = pool.allocate()
        with self.assertRaises(RuntimeError):
            mgr.restore_hit(req, 64)

    def test_restore_hit_noop_without_hit(self):
        mgr, pool, copies = make_manager()
        req = self._hit_request(64)
        req.mamba_cache_index = pool.allocate()
        mgr.restore_hit(req, 0)
        self.assertEqual(copies, [])


class TestEvictionCoupling(unittest.TestCase):
    def test_last_block_eviction_drops_snapshot(self):
        """The core lifecycle coupling: when the last KV block carrying a
        prefix hash is deallocated, the block manager drops that hash's
        snapshot through the evict hook. Unpinning alone does NOT
        deallocate - eviction is lazy (try_free_blocks on pressure) - so
        the test drives a real allocation after the unpin."""
        from infinilm.llm.cache_manager import BlockManager

        # A tiny pool forces eviction as soon as the unpinned blocks are
        # needed again; every block carries a distinct chain hash.
        bm = BlockManager(4, 16)
        mgr, pool, copies = make_manager()
        bm.snapshot_evict_hook = mgr.on_prefix_evicted
        req = _make_request("e", 64, prefix_caching=True)
        alloc = bm.allocate_slots(64, num_computed_tokens=0)
        self.assertIsNotNone(alloc)
        blocks, _slot_mapping = alloc
        self.assertEqual(len(blocks), 4)
        bm.publish_computed_blocks(blocks, req.block_hashes, 0, 64)

        row = pool.allocate()
        req.mamba_cache_index = row

        class _SnapReq:
            mamba_cache_index = row

        mgr.save_at_boundary(_SnapReq(), 64, req.block_hashes)
        self.assertTrue(mgr.has_snapshot(req.block_hashes[3]))
        free_before = mgr.pool.get_num_free_slots()

        # Unpin everything: refs hit 0, but nothing is deallocated yet and
        # the snapshot survives.
        bm.free_blocks(list(reversed(blocks)))
        self.assertTrue(mgr.has_snapshot(req.block_hashes[3]))
        self.assertEqual(mgr.pool.get_num_free_slots(), free_before)

        # Allocation pressure: the pool must evict the unpinned blocks,
        # and the last carrier of each hash triggers the hook, which
        # drops the snapshot keyed to that hash.
        alloc2 = bm.allocate_slots(64, num_computed_tokens=0)
        self.assertIsNotNone(alloc2)
        self.assertFalse(mgr.has_snapshot(req.block_hashes[3]))
        self.assertEqual(mgr.pool.get_num_free_slots(), free_before + 1)

        # The freed slot is reusable.
        copies.clear()
        mgr.save_at_boundary(_SnapReq(), 64, req.block_hashes)
        self.assertEqual(len(copies), 1)


if __name__ == "__main__":
    unittest.main()
