"""Periodic scheduler statistics: throughput, queue depth, cache usage.

Owns every counter behind the vLLM-style stats line plus the rolling
prefix-cache hit-rate window (vLLM CachingMetrics semantics), the 10s
emission gate with its SGLang-style idle suppression, and the line
formatting itself. The scheduler calls in from three places: record
prefill/decode tokens as rows enter batches, record one prefix lookup
per admission, and maybe_log() once per schedule() tail.

The scheduler thread is the only writer, so there is no locking.
"""

import logging
import time
from collections import deque

logger = logging.getLogger(__name__)

# Seconds between stats lines.
LOG_INTERVAL = 10.0

# Number of most-recent requests the logged prefix-cache hit rate
# covers; matches the vLLM CachingMetrics default.
PREFIX_HIT_RATE_WINDOW = 1000


class SchedulerStats:
    """Counter set and formatter behind the scheduler's periodic log."""

    def __init__(self, prefix_caching_enabled: bool):
        self._prefix_caching_enabled = prefix_caching_enabled
        self._last_log = time.monotonic()
        self._prefill_tokens = 0
        self._decode_tokens = 0
        # Rolling prefix-cache hit-rate window: per-request
        # (prompt_length, hits) over the most recent N requests.
        self._prefix_query_requests = 0
        self._prefix_query_total = 0
        self._prefix_query_hit = 0
        self._prefix_query_queue: deque[tuple[int, int]] = deque()

    def record_prefill(self, num_tokens: int) -> None:
        self._prefill_tokens += num_tokens

    def record_decode(self, num_rows: int = 1) -> None:
        self._decode_tokens += num_rows

    def record_prefix_query(self, prompt_length: int, num_hits: int) -> None:
        """Aggregate one request's prefix-cache lookup into the rolling
        window: the hit rate covers the most recent N admitted requests."""
        self._prefix_query_requests += 1
        self._prefix_query_total += prompt_length
        self._prefix_query_hit += num_hits
        self._prefix_query_queue.append((prompt_length, num_hits))
        while len(self._prefix_query_queue) > PREFIX_HIT_RATE_WINDOW:
            old_prompt, old_hit = self._prefix_query_queue.popleft()
            self._prefix_query_total -= old_prompt
            self._prefix_query_hit -= old_hit

    def maybe_log(
        self,
        running_qsize: int,
        waiting_qsize: int,
        cache_manager,
        mamba_cache_manager=None,
        snapshot_manager=None,
    ) -> None:
        """Emit the stats line when the interval elapsed; stay quiet while
        the engine is idle (SGLang-style) instead of printing a wall of
        zero-throughput lines, but keep advancing the window so the next
        active log is not diluted.

        ``cache_manager`` supplies the KV block view, the optional mamba
        managers append their rows/snapshots sections.
        """
        now = time.monotonic()
        elapsed = now - self._last_log
        if elapsed < LOG_INTERVAL:
            return
        prefill_tps = self._prefill_tokens / elapsed
        decode_tps = self._decode_tokens / elapsed
        if (
            not self._prefill_tokens
            and not self._decode_tokens
            and not running_qsize
            and not waiting_qsize
            and (not self._prefix_caching_enabled or not self._prefix_query_requests)
        ):
            self._last_log = now
            return
        self._last_log = now
        live_blocks = sum(
            1
            for block_id in cache_manager.used_block_ids
            if cache_manager.blocks[block_id].ref_count > 0
        )
        parts = [
            "Running: %d reqs, Waiting: %d reqs" % (running_qsize, waiting_qsize),
            "Prefill: %.0f tok/s, Generation: %.2f tok/s" % (prefill_tps, decode_tps),
            "KV cache usage: %.1f%% (%d/%d blocks)"
            % (
                100.0 * live_blocks / max(1, cache_manager.num_blocks),
                live_blocks,
                cache_manager.num_blocks,
            ),
        ]
        if mamba_cache_manager is not None:
            parts.append(
                "Mamba rows: %d/%d used"
                % (
                    len(mamba_cache_manager.used_block_ids),
                    mamba_cache_manager.num_blocks,
                )
            )
        if self._prefix_caching_enabled:
            parts.append(
                "Prefix cache hit rate: %.2f%%"
                % (100.0 * self._prefix_query_hit / max(1, self._prefix_query_total))
            )
        snapshot_line = (
            snapshot_manager.stats_line() if snapshot_manager is not None else None
        )
        if snapshot_line is not None:
            parts.append("Mamba snapshots: " + snapshot_line)
        logger.info(" | ".join(parts))
        self._prefill_tokens = 0
        self._decode_tokens = 0
        if snapshot_manager is not None:
            snapshot_manager.reset_stats()
        # Idle gate only: without this reset the first request suppresses
        # the quiet branch forever and an idle server logs every 10s.
        self._prefix_query_requests = 0
