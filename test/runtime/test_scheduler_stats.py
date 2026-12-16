"""Unit tests for the extracted scheduler statistics module.

Time is faked: tests construct the stats object at t=0 and age the
clock past LOG_INTERVAL before expecting an emission.
"""

import unittest
from unittest import mock


class _FakeClock:
    """Stand-in for the ``time`` module inside scheduler_stats."""

    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def advance(self, seconds):
        self.now += seconds


class FakeCacheManager:
    """Minimal KV view for the stats formatter."""

    def __init__(self, num_blocks=10, refs=None):
        self.num_blocks = num_blocks
        self.block_size = 16
        self.blocks = [mock.MagicMock(ref_count=0) for _ in range(num_blocks)]
        self.used_block_ids = set(range(num_blocks))
        for idx in refs or []:
            self.blocks[idx].ref_count = 1


class FakeMambaCacheManager:
    def __init__(self, num_blocks=8, used=3):
        self.num_blocks = num_blocks
        self.used_block_ids = set(range(used))


class FakeSnapshotManager:
    def __init__(self, saves=2, restores=1, free=5):
        self._line = "%d saved, %d restored, %d slots free" % (saves, restores, free)
        self.reset_calls = 0

    def stats_line(self):
        return self._line

    def reset_stats(self):
        self.reset_calls += 1


class SchedulerStatsTest(unittest.TestCase):
    def setUp(self):
        self.clock = _FakeClock()
        patcher = mock.patch("infinilm.llm.scheduler_stats.time", self.clock)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _stats(self, prefix=True):
        from infinilm.llm.scheduler_stats import SchedulerStats

        return SchedulerStats(prefix_caching_enabled=prefix)

    def _age(self):
        from infinilm.llm import scheduler_stats

        self.clock.advance(scheduler_stats.LOG_INTERVAL)

    def _emit(self, stats, cm, **kw):
        """Age past the gate, then return the emitted stats line."""
        self._age()
        with self.assertLogs("infinilm.llm.scheduler_stats", level="INFO") as logs:
            stats.maybe_log(1, 0, cm, **kw)
        return logs.output[-1]

    def _quiet(self, stats, cm, **kw):
        """Age past the gate and assert nothing is emitted."""
        from infinilm.llm import scheduler_stats

        self._age()
        with mock.patch.object(scheduler_stats.logger, "info") as info:
            stats.maybe_log(0, 0, cm, **kw)
        info.assert_not_called()

    def test_quiet_when_idle(self):
        stats = self._stats()
        self._quiet(stats, FakeCacheManager())

    def test_first_request_then_quiet_again(self):
        """Round-1 bug #6: the idle gate used a counter never reset, so the
        first request silenced the quiet branch forever."""
        stats = self._stats()
        cm = FakeCacheManager()
        stats.record_prefix_query(64, 0)
        line = self._emit(stats, cm)
        self.assertIn("Prefix cache hit rate", line)
        # Counters reset at emission; the next idle tick is quiet again.
        self._quiet(stats, cm)

    def test_throughput_and_usage_rendered(self):
        stats = self._stats()
        cm = FakeCacheManager(num_blocks=10, refs=[0, 1, 2])
        stats.record_prefill(300)
        stats.record_decode(20)
        line = self._emit(stats, cm)
        self.assertIn("Running: 1 reqs, Waiting: 0 reqs", line)
        self.assertIn("Prefill: 30 tok/s, Generation: 2.00 tok/s", line)
        self.assertIn("KV cache usage: 30.0% (3/10 blocks)", line)

    def test_rolling_window_drops_old_entries(self):
        from infinilm.llm.scheduler_stats import PREFIX_HIT_RATE_WINDOW

        stats = self._stats()
        for _ in range(PREFIX_HIT_RATE_WINDOW):
            stats.record_prefix_query(10, 10)  # 100% so far
        stats.record_prefix_query(10, 0)  # push one miss through
        # The window keeps the most recent N requests: the miss is in and
        # exactly one 100% request dropped out. The request counter is
        # lifetime (it only feeds the idle gate), so it sits one above.
        self.assertEqual(len(stats._prefix_query_queue), PREFIX_HIT_RATE_WINDOW)
        self.assertEqual(stats._prefix_query_requests, PREFIX_HIT_RATE_WINDOW + 1)
        self.assertEqual(stats._prefix_query_total, PREFIX_HIT_RATE_WINDOW * 10)
        self.assertEqual(stats._prefix_query_hit, (PREFIX_HIT_RATE_WINDOW - 1) * 10)

    def test_mamba_sections_appended_and_reset(self):
        stats = self._stats()
        cm = FakeCacheManager()
        mm = FakeMambaCacheManager(used=3)
        snap = FakeSnapshotManager(saves=2, restores=1, free=5)
        stats.record_prefill(50)
        line = self._emit(stats, cm, mamba_cache_manager=mm, snapshot_manager=snap)
        self.assertIn("Mamba rows: 3/8 used", line)
        self.assertIn("Mamba snapshots: 2 saved, 1 restored, 5 slots free", line)
        self.assertEqual(snap.reset_calls, 1)
        # Stats counters reset with the line.
        self.assertEqual(stats._prefill_tokens, 0)

    def test_prefix_section_hidden_when_caching_disabled(self):
        stats = self._stats(prefix=False)
        cm = FakeCacheManager()
        stats.record_decode(5)
        line = self._emit(stats, cm)
        self.assertNotIn("Prefix cache hit rate", line)
        self.assertIn("Generation: 0.50 tok/s", line)


if __name__ == "__main__":
    unittest.main()
