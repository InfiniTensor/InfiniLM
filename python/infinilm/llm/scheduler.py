"""
Scheduler - Request scheduling and batch management with Paged Attention KV Cache.
"""

import logging

from infinilm._v4_profile import PROFILE as _v4_profile

import os
import time
import queue
import threading

if _v4_profile == "dynamic_offset":
    from collections import deque
from contextlib import ExitStack, contextmanager
from typing import List, Optional

if _v4_profile in ("channel_int8", "packed_int4"):
    from infinilm.llm.priority_request_queue import PriorityRequestQueue
else:
    import janus

from infinilm.llm.cache_manager import BlockManager
from infinilm.llm.mamba_snapshot_pool import build_mamba_caches

if _v4_profile == "dynamic_offset":
    from infinilm.llm.deepseek_v4_cache_manager import SlidingWindowBlockManager
from infinilm.llm.nsa_paged_owner import OwnerClock, capture_owner_batch, claim_first
from infinilm.llm.request import InferenceRequest, RequestStatus
from infinilm.llm.scheduler_stats import SchedulerStats

logger = logging.getLogger(__name__)


class _SpeculativeCacheReservation:
    """One verification's fixed bindings; never reused by another batch."""

    def __init__(self, ops):
        self.ops = ops
        if _v4_profile in ("channel_int8", "packed_int4"):
            self.rows = []  # (request, base length, original table, provisional table, draft count)
            self.scratch_pages = ()
        elif _v4_profile == "dynamic_offset":
            self.rows = []  # (request, base length, original tables, provisional tables, count)
        else:
            self.rows = []  # (request, base length, original table, provisional table, draft count)
        self.submitted = False
        self.completed = False

    def _assert_active(self):
        if (
            self.ops._scheduler._scheduler_thread_id != threading.get_ident()
            or self.ops._pending is not self
        ):
            raise RuntimeError("verification belongs to its active Scheduler thread")

    def mark_submitted(self):
        self._assert_active()
        if self.submitted:
            raise RuntimeError("verification reservation cannot be submitted twice")
        self.submitted = True

    if _v4_profile in ("channel_int8", "packed_int4"):

        def permits_packed_direct_target(self, tables):
            self._assert_active()
            scheduler = self.ops._scheduler
            owner_limit = (
                scheduler.max_batch_size
                if scheduler.max_batch_size in (8, 16)
                and os.getenv("INFINILM_MTP_GRAPH_C8") == "1"
                else 3
            )
            if (
                not self.submitted
                or self.completed
                or self.scratch_pages
                or not 1 <= len(self.rows) <= min(scheduler.max_batch_size, owner_limit)
                or scheduler.enable_prefix_caching
                or not all(tables)
                or tables != tuple(provisional for _, _, _, provisional, _ in self.rows)
            ):
                return False
            for req, base, original, _, _ in self.rows:
                if (
                    scheduler._active_requests.get(req.request_id) is not req
                    or req._paged_completion_state != "active"
                    or req.is_aborted()
                    or req.num_local_cached_tokens != base - 1
                    or req.get_total_length() != base
                    or tuple(req.block_table) != original
                ):
                    return False
            pages = tuple(page for table in tables for page in table)
            return self.ops._cache_manager.has_private_unpublished_pages(pages)

        def reserve_branch_tables(self, ends):
            """Give candidates private page tables within this single-owner verify."""
            self._assert_active()
            if self.submitted or self.scratch_pages or len(self.rows) != 1:
                raise RuntimeError(
                    "packed NextN branches require an unused single-owner reservation"
                )
            _, base, _, _, draft_count = self.rows[0]
            if not 2 <= len(ends) <= 3 or any(
                not base < end <= base + draft_count for end in ends
            ):
                raise ValueError(
                    "packed NextN branch exceeds its verification reservation"
                )
            return self._allocate_branch_tables(ends)

        def require_exclusive_branch_parents(self):
            self._assert_active()
            manager = self.ops._cache_manager
            pages = [page for _, _, _, table, _ in self.rows for page in table]
            if (
                self.submitted
                or self.ops._scheduler.enable_prefix_caching
                or not manager.has_private_unpublished_pages(pages)
            ):
                raise RuntimeError(
                    "Shared-prefix verification requires exclusively leased parent pages"
                )

        def reserve_owner_branch_tables(self, ends_by_owner):
            """Reserve all candidate pages together before any owner's Draft writes."""
            self._assert_active()
            if (
                self.submitted
                or self.scratch_pages
                or len(self.rows) != len(ends_by_owner)
            ):
                raise RuntimeError("Invalid multi-owner branch reservation")
            for row, ends in zip(self.rows, ends_by_owner):
                _, base, _, _, count = row
                if not 1 <= len(ends) <= 3 or any(
                    not base < end <= base + count for end in ends
                ):
                    raise ValueError("Branch depth exceeds its owner's reservation")
            tables = iter(
                self._allocate_branch_tables(
                    [end for ends in ends_by_owner for end in ends]
                )
            )
            return tuple(tuple(next(tables) for _ in ends) for ends in ends_by_owner)

        def _allocate_branch_tables(self, ends):
            manager = self.ops._cache_manager
            page_size = manager.block_size
            counts = [(end + page_size - 1) // page_size for end in ends]
            required = sum(counts)
            available = manager.get_total_usable_blocks()
            if required > available:
                raise RuntimeError(
                    f"No available cache blocks for packed NextN branches: need {required}, have {available}"
                )
            self.scratch_pages = manager.allocate_private_blocks(required)
            tables = []
            offset = 0
            for count in counts:
                tables.append(tuple(self.scratch_pages[offset : offset + count]))
                offset += count
            return tuple(tables)

        def release_branch_tables(self):
            if self.scratch_pages:
                self.ops._cache_manager.release_private_blocks(self.scratch_pages)
                self.scratch_pages = ()

    def mark_completed(self):
        self._assert_active()
        if not self.submitted or self.completed:
            raise RuntimeError("verification has no unfinished submitted reservation")
        if _v4_profile in ("channel_int8", "packed_int4"):
            self.release_branch_tables()
        self.completed = True

    def commit(self, keep_lengths):
        self._assert_active()
        if not self.completed:
            raise RuntimeError("verification must complete before cache publication")
        if len(keep_lengths) != len(self.rows):
            raise ValueError("one accepted length is required per verification row")
        for (_, base, _, _, count), length in zip(self.rows, keep_lengths):
            if type(length) is not int or not base <= length <= base + count:
                raise ValueError("accepted length exceeds its verification reservation")
        with ExitStack() as locks:
            for req, _, _, _, _ in self.rows:
                locks.enter_context(req._terminal_lock)
            if _v4_profile == "dynamic_offset":
                for req, base, originals, _, _ in self.rows:
                    if (
                        self.ops._scheduler._active_requests.get(req.request_id)
                        is not req
                    ):
                        raise RuntimeError(
                            "verification request changed before cache publication"
                        )
                    if req.get_total_length() != base:
                        raise RuntimeError(
                            "verification request length changed before cache publication"
                        )
                    for field_name, original in originals.items():
                        if tuple(getattr(req, field_name)) != original:
                            raise RuntimeError(
                                "verification request cache table changed before publication"
                            )
            else:
                for req, base, original, _, _ in self.rows:
                    if (
                        self.ops._scheduler._active_requests.get(req.request_id)
                        is not req
                        or req.get_total_length() != base
                        or tuple(req.block_table) != original
                    ):
                        raise RuntimeError(
                            "verification request changed before cache publication"
                        )
            lengths = [
                base if req.is_aborted() else length
                for (req, base, _, _, _), length in zip(self.rows, keep_lengths)
            ]
            if _v4_profile == "dynamic_offset":
                tables_by_field = {}
                for manager, field_name in self.ops._cache_groups():
                    tables_by_field[field_name] = manager.truncate_blocks_many(
                        [tables[field_name] for _, _, _, tables, _ in self.rows],
                        lengths,
                    )
                for row_index, (req, _, _, _, _) in enumerate(self.rows):
                    for field_name, tables in tables_by_field.items():
                        setattr(req, field_name, tables[row_index])
                    req.num_blocks = len(req.block_table)
                    req.slot_mapping = []
            else:
                tables = self.ops._cache_manager.truncate_blocks_many(
                    [table for _, _, _, table, _ in self.rows], lengths
                )
                for (req, _, _, _, _), table in zip(self.rows, tables):
                    req.block_table = table
                    req.num_blocks = len(table)
                    req.slot_mapping = []
            self.ops._pending = None


class SpeculativeCacheOps:
    """Scheduler-owned reservation, publication and retirement of verify pages."""

    def __init__(self, scheduler):
        self._scheduler = scheduler
        self._cache_manager = scheduler.cache_manager
        self._pending = None

    def assert_idle(self):
        if self._pending is not None:
            raise RuntimeError("speculative verification still owns cache reservations")

    if _v4_profile == "dynamic_offset":

        def _cache_groups(self):
            if getattr(self._scheduler, "enable_deepseek_v4_cache", False):
                return self._scheduler._deepseek_v4_cache_groups()
            return [(self._cache_manager, "block_table")]

        @contextmanager
        def reserve_batch(self, candidates, counts):
            self._scheduler._ensure_scheduler_thread()
            if len(candidates) != len(counts):
                raise ValueError("one reservation count is required per candidate")
            requests = [candidate["req"] for candidate in candidates]
            if not requests:
                raise ValueError("reservation requires a non-empty batch")
            if len({id(req) for req in requests}) != len(requests):
                raise ValueError("reservation batch repeats a request")
            groups = self._cache_groups()
            for candidate, count in zip(candidates, counts):
                if type(count) is not int or count <= 0:
                    raise ValueError("reservation counts must be positive integers")
                req = candidate["req"]
                if (
                    self._scheduler._active_requests.get(req.request_id) is not req
                    or req._paged_completion_state != "active"
                    or candidate["base_len"] != req.get_total_length()
                ):
                    raise RuntimeError(
                        "reservation requires current Scheduler request ownership"
                    )
                for manager, field_name in groups:
                    manager._validate_truncate_blocks(
                        getattr(req, field_name), candidate["base_len"]
                    )

            batch = _SpeculativeCacheReservation(self)
            self._pending = batch
            try:
                for candidate, count in zip(candidates, counts):
                    req, base = candidate["req"], candidate["base_len"]
                    originals = {
                        field_name: tuple(getattr(req, field_name))
                        for _, field_name in groups
                    }
                    tables = {}
                    try:
                        for manager, field_name in groups:
                            table, slots = manager.append_slots(
                                list(originals[field_name]), base + 1, count
                            )
                            tables[field_name] = table
                            if field_name == "block_table":
                                candidate["slot_mapping"] = slots
                    except BaseException:
                        for manager, field_name in groups:
                            table = tables.get(field_name)
                            if table is None:
                                continue
                            original_size = len(originals[field_name])
                            manager.release_provisional_blocks(table[original_size:])
                        raise
                    candidate["cache_tables"] = tables
                    candidate["block_table"] = tables["block_table"]
                    batch.rows.append((req, base, originals, tables, count))

                slots = [
                    slot
                    for candidate in candidates
                    for slot in candidate["slot_mapping"]
                ]
                if len(slots) != len(set(slots)):
                    raise RuntimeError(
                        "verification batch overlaps writable cache slots"
                    )
                batch.rows = tuple(batch.rows)
                yield batch
                if self._pending is batch:
                    raise RuntimeError("reservation exited without a commit")
            finally:
                if self._pending is batch:
                    if batch.submitted and not batch.completed:
                        self._scheduler._completion_failed = True
                    else:
                        try:
                            lengths = [base for _, base, _, _, _ in batch.rows]
                            for manager, field_name in groups:
                                manager.truncate_blocks_many(
                                    [
                                        tables[field_name]
                                        for _, _, _, tables, _ in batch.rows
                                    ],
                                    lengths,
                                )
                        except BaseException:
                            self._scheduler._completion_failed = True
                            raise
                        self._pending = None

    @contextmanager
    def verify_batch(self, candidates):
        if _v4_profile in ("channel_int8", "packed_int4"):
            self._scheduler._ensure_scheduler_thread()
            requests = [candidate["req"] for candidate in candidates]
            if not requests:
                raise ValueError("verification requires a non-empty batch")
            if len({id(req) for req in requests}) != len(requests):
                raise ValueError("verification batch repeats a request")
            for candidate in candidates:
                req = candidate["req"]
                if (
                    self._scheduler._active_requests.get(req.request_id) is not req
                    or req._paged_completion_state != "active"
                    or candidate["base_len"] != req.get_total_length()
                ):
                    raise RuntimeError(
                        "verification requires current Scheduler request ownership"
                    )
                self._cache_manager._validate_truncate_blocks(
                    req.block_table, candidate["base_len"]
                )
            batch = _SpeculativeCacheReservation(self)
            self._pending = batch
            try:
                for candidate in candidates:
                    req, base = candidate["req"], candidate["base_len"]
                    count = candidate.get("draft_count")
                    if count is None:
                        count = len(candidate["draft_tokens"])
                    original = tuple(req.block_table)
                    table, slots = self._cache_manager.append_slots(
                        list(original), base + 1, count
                    )
                    batch.rows.append((req, base, original, tuple(table), count))
                    candidate["block_table"] = table
                    candidate["slot_mapping"] = slots
                slots = [slot for row in candidates for slot in row["slot_mapping"]]
                if len(slots) != len(set(slots)):
                    raise RuntimeError(
                        "verification batch overlaps writable cache slots"
                    )
                batch.rows = tuple(batch.rows)
                yield batch
                if self._pending is batch:
                    raise RuntimeError("verification batch exited without a commit")
            finally:
                if self._pending is batch:
                    if batch.submitted and not batch.completed:
                        # Native failure is not proof of stream/collective quiescence.
                        # Retain original and provisional pages and prevent reuse.
                        self._scheduler._completion_failed = True
                    else:
                        try:
                            batch.release_branch_tables()
                            self._cache_manager.truncate_blocks_many(
                                [table for _, _, _, table, _ in batch.rows],
                                [base for _, base, _, _, _ in batch.rows],
                            )
                        except BaseException:
                            self._scheduler._completion_failed = True
                            raise
                        self._pending = None
        elif _v4_profile == "dynamic_offset":
            counts = [len(candidate["draft_tokens"]) for candidate in candidates]
            with self.reserve_batch(candidates, counts) as batch:
                yield batch
        else:
            self._scheduler._ensure_scheduler_thread()
            requests = [candidate["req"] for candidate in candidates]
            if not requests:
                raise ValueError("verification requires a non-empty batch")
            if len({id(req) for req in requests}) != len(requests):
                raise ValueError("verification batch repeats a request")
            for candidate in candidates:
                req = candidate["req"]
                if (
                    self._scheduler._active_requests.get(req.request_id) is not req
                    or req._paged_completion_state != "active"
                    or candidate["base_len"] != req.get_total_length()
                ):
                    raise RuntimeError(
                        "verification requires current Scheduler request ownership"
                    )
                self._cache_manager._validate_truncate_blocks(
                    req.block_table, candidate["base_len"]
                )
            batch = _SpeculativeCacheReservation(self)
            self._pending = batch
            try:
                for candidate in candidates:
                    req, base = candidate["req"], candidate["base_len"]
                    count = len(candidate["draft_tokens"])
                    original = tuple(req.block_table)
                    table, slots = self._cache_manager.append_slots(
                        list(original), base + 1, count
                    )
                    batch.rows.append((req, base, original, tuple(table), count))
                    candidate["block_table"] = table
                    candidate["slot_mapping"] = slots
                slots = [slot for row in candidates for slot in row["slot_mapping"]]
                if len(slots) != len(set(slots)):
                    raise RuntimeError(
                        "verification batch overlaps writable cache slots"
                    )
                batch.rows = tuple(batch.rows)
                yield batch
                if self._pending is batch:
                    raise RuntimeError("verification batch exited without a commit")
            finally:
                if self._pending is batch:
                    if batch.submitted and not batch.completed:
                        # Native failure is not proof of stream/collective quiescence.
                        # Retain original and provisional pages and prevent reuse.
                        self._scheduler._completion_failed = True
                    else:
                        try:
                            self._cache_manager.truncate_blocks_many(
                                [table for _, _, _, table, _ in batch.rows],
                                [base for _, base, _, _, _ in batch.rows],
                            )
                        except BaseException:
                            self._scheduler._completion_failed = True
                            raise
                        self._pending = None


class SchedulerOutput:
    """Scheduler output containing scheduled requests and execution phase info."""

    def __init__(
        self,
        scheduled_requests: List[InferenceRequest],
        is_prefill: bool = False,
        speculative_cache_ops: Optional[SpeculativeCacheOps] = None,
        nsa_owner=None,
        num_decode_requests: int | None = None,
    ):
        self.scheduled_requests = scheduled_requests
        self.num_requests = len(scheduled_requests)
        self.is_prefill = is_prefill  # True if the batch contains prefill work.
        # Decode rows lead a mixed batch. Pure batches use the same boundary.
        if num_decode_requests is None:
            num_decode_requests = 0 if is_prefill else self.num_requests
        self.num_decode_requests = num_decode_requests
        self.speculative_cache_ops = speculative_cache_ops
        self.kv_connector_metadata = None
        self.nsa_owner = nsa_owner


class Scheduler:
    """Request scheduler with integrated BlockManager for KV cache management.

    Scheduling logic:
    1. Running queue: Check for new blocks needed, update slot_mapping
    2. Waiting queue: Try block reuse (prefix caching), allocate new blocks
    3. Reference counting: Free blocks when requests complete
    """

    if _v4_profile in ("channel_int8", "packed_int4"):

        def __init__(
            self,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_num_batched_tokens: int = 1024,
            connector=None,
            has_mamba_cache: bool = False,
            has_linear_attention_layers: bool = False,
            num_mamba_cache_blocks: int | None = None,
            enable_prefix_caching: bool = True,
            nsa_owner_pool_epoch: int | None = None,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            enable_deepseek_v4_mtp: bool = False,
            serial_requests: bool = False,
            on_aborted_request=None,
        ):
            if nsa_owner_pool_epoch is not None and (
                connector is not None or has_mamba_cache
            ):
                raise ValueError(
                    "NSA owner slice excludes connectors and recurrent cache"
                )
            if serial_requests and max_batch_size != 1:
                raise ValueError("serial paged scheduling requires max_batch_size=1")
            self.waiting_queue = PriorityRequestQueue()
            self.running_queue = PriorityRequestQueue()
            self.max_batch_size = max_batch_size
            self.enable_deepseek_v4_mtp = enable_deepseek_v4_mtp
            self.serial_requests = serial_requests
            self._on_aborted_request = on_aborted_request

            self.finished_receiving_kv_req_ids: set[str] = set()
            self.failed_receiving_kv_req_ids: set[str] = set()
            self.pending_free_blocks: dict[str, list[int]] = {}
            self.pending_kv_decode_blocks: int = 0
            self.remote_kv_requests: dict[str, InferenceRequest] = {}
            # Only live requests are retained; remote pending pages remain keyed by
            # request ID until their connector event arrives.
            self._active_requests: dict[str, InferenceRequest] = {}
            self._dequeued_request: InferenceRequest | None = None
            self._scheduler_thread_id: int | None = None
            self._completion_failed = False
            self._nsa_pending_handoff = None

            self._nsa_owner_clock = (
                OwnerClock(nsa_owner_pool_epoch)
                if nsa_owner_pool_epoch is not None
                else None
            )
            self.cache_manager = BlockManager(
                num_blocks=num_blocks,
                block_size=block_size,
                **(
                    {"nsa_owner_clock": self._nsa_owner_clock}
                    if self._nsa_owner_clock is not None
                    else {}
                ),
            )
            if _v4_profile == "packed_int4":
                self.cache_manager.recycle_window_tail = (
                    os.getenv("INFINILM_DSV4_COMPACT_WINDOW") == "1"
                    and not enable_prefix_caching
                    and not has_mamba_cache
                    and connector is None
                    and self._nsa_owner_clock is None
                )
            self.has_mamba_cache = has_mamba_cache
            # Linear-attention state snapshots keyed by prefix block hash: a
            # Sizing, reservation, capability gating, slot -> tail-row
            # conversion, warn-once and stats all live in the mamba module's
            # factory; (None, None) simply disables snapshot reuse (mamba
            # requests then skip KV prefix reuse entirely - see
            # _truncate_mamba_prefill_hit).
            (
                self.mamba_cache_manager,
                self.mamba_snapshot_pool,
            ) = build_mamba_caches(
                has_mamba_cache=has_mamba_cache,
                enable_prefix_caching=enable_prefix_caching,
                supports_snapshots=has_linear_attention_layers,
                num_mamba_cache_blocks=num_mamba_cache_blocks,
                num_blocks=num_blocks,
                block_size=block_size,
                copy_rows=self._copy_mamba_rows,
            )
            if self.mamba_snapshot_pool is not None:
                self.cache_manager.snapshot_evict_hook = self._on_mamba_snapshot_evicted
            # Engine callback copying state rows between mamba rows; injected
            # by the engine once the model is ready (None until then).
            self.mamba_state_copier = None
            self.speculative_cache_ops = SpeculativeCacheOps(self)
            self.block_size = block_size
            self.max_num_batched_tokens = max_num_batched_tokens
            # vLLM-style periodic throughput / cache-hit logging; counters,
            # the rolling hit-rate window and the idle gate live in the stats
            # module (scheduler_stats.SchedulerStats).
            self._stats = SchedulerStats(prefix_caching_enabled=enable_prefix_caching)
            self._decode_admission_sequence = 0
            self._decode_priority = {}
            self._paused_running_requests: List[InferenceRequest] = []
            self._kv_admission_reserve_blocks = (
                max(4, self.max_batch_size // 4)
                if not enable_deepseek_v4_mtp
                and self.cache_manager.num_blocks >= 4 * self.max_batch_size
                else 0
            )
            self.connector = connector
            self.enable_prefix_caching = enable_prefix_caching
            # Chunked prefill: cap one request's prefill step at this many
            # tokens (block aligned). 0 disables chunking, preserving the
            # "a single request always makes progress" behavior. Disabled
            # with KV connectors and NSA, whose resume paths assume whole
            # -prompt prefills.
            self.chunked_prefill_size = None
            if chunked_prefill_size and (
                connector is not None or nsa_owner_pool_epoch is not None
            ):
                logger.warning(
                    "chunked_prefill_size disabled: incompatible with "
                    "KV connectors and NSA owner pools"
                )
                chunked_prefill_size = 0
            if chunked_prefill_size:
                if chunked_prefill_size < block_size:
                    raise ValueError(
                        f"chunked_prefill_size must be >= block_size "
                        f"({block_size}), got {chunked_prefill_size}"
                    )
                # Intermediate chunks must end at a page boundary so the next
                # step can extend the cached block table.
                chunked_prefill_size = min(
                    chunked_prefill_size // block_size * block_size,
                    max_num_batched_tokens // block_size * block_size,
                )
                if chunked_prefill_size < block_size:
                    raise ValueError(
                        f"max_num_batched_tokens ({max_num_batched_tokens}) "
                        f"must be >= block_size ({block_size}) to use "
                        "chunked prefill"
                    )
                self.chunked_prefill_size = chunked_prefill_size
            if enable_mixed_batching and connector is not None:
                logger.warning(
                    "--enable-mixed-batching disabled because a KV connector is configured; "
                    "using separate prefill and decode batches"
                )
                enable_mixed_batching = False
            self.enable_mixed_batching = enable_mixed_batching
            if self.enable_mixed_batching and (
                has_mamba_cache or nsa_owner_pool_epoch is not None
            ):
                raise ValueError(
                    "mixed batching requires standard local paged attention"
                )
            # A whole prompt deferred by decode tokens gets the first row next time.
            # Like other dequeued requests it is already owned by _active_requests.
            self._whole_prefill_retry: InferenceRequest | None = None
            # The separate-batch policy alternates between
            # prefill and decode batches so a long chunked prompt
            # cannot starve decode work already in the running queue.

            # Bound the waiting time for existing requests, even for a stream of new arrivals.
            self._mtp_burst_limit = 1
            if (
                self.max_batch_size == 16
                and not self.chunked_prefill_size
                and os.getenv("INFINILM_MTP_GRAPH_C8") == "1"
            ):
                # The full TP8 batch can reuse a single padded verification graph.
                # Preserve the original eight-prefill cap for existing deployments.
                burst = os.getenv("IND03_BURST")
                if burst == "1":
                    self._mtp_burst_limit = 8
                elif burst == "16" and self.enable_deepseek_v4_mtp:
                    self._mtp_burst_limit = self.max_batch_size
            self._mtp_prefills = 0
            # Alternate prefill and decode when both phases have runnable work.
            self._last_batch_was_prefill = False
    elif _v4_profile == "dynamic_offset":

        def __init__(
            self,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_num_batched_tokens: int = 1024,
            connector=None,
            has_mamba_cache: bool = False,
            has_linear_attention_layers: bool = False,
            num_mamba_cache_blocks: int | None = None,
            enable_prefix_caching: bool = True,
            nsa_owner_pool_epoch: int | None = None,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            enable_deepseek_v4_cache: bool = False,
            decode_query_budget: int = 1,
            decode_lookahead_tokens: int = 1,
        ):
            if nsa_owner_pool_epoch is not None and (
                connector is not None or has_mamba_cache
            ):
                raise ValueError(
                    "NSA owner slice excludes connectors and recurrent cache"
                )
            self.waiting_queue = janus.Queue()
            self.running_queue = janus.Queue()
            self.max_batch_size = max_batch_size
            self.single_prefill_step = (
                os.getenv("INFINILM_SINGLE_PREFILL_STEP", "0") == "1"
            )
            self.dynamic_single_prefill_min_tokens = int(
                os.getenv("INFINILM_DYNAMIC_SINGLE_PREFILL_MIN_TOKENS", "0")
            )

            self.finished_receiving_kv_req_ids: set[str] = set()
            self.failed_receiving_kv_req_ids: set[str] = set()
            self.pending_free_blocks: dict[str, list[int]] = {}
            self.pending_kv_decode_blocks: int = 0
            self.remote_kv_requests: dict[str, InferenceRequest] = {}
            # Only live requests are retained; remote pending pages remain keyed by
            # request ID until their connector event arrives.
            self._active_requests: dict[str, InferenceRequest] = {}
            self._dequeued_request: InferenceRequest | None = None
            self._scheduler_thread_id: int | None = None
            self._completion_failed = False
            self._nsa_pending_handoff = None

            self._nsa_owner_clock = (
                OwnerClock(nsa_owner_pool_epoch)
                if nsa_owner_pool_epoch is not None
                else None
            )
            self.cache_manager = BlockManager(
                num_blocks=num_blocks,
                block_size=block_size,
                **(
                    {"nsa_owner_clock": self._nsa_owner_clock}
                    if self._nsa_owner_clock is not None
                    else {}
                ),
            )
            self.enable_deepseek_v4_cache = enable_deepseek_v4_cache
            self._compact_v4_state = False
            self.swa_cache_manager = None
            self.ratio4_cache_manager = None
            self.ratio128_cache_manager = None
            self.state4_cache_manager = None
            self.state128_cache_manager = None
            if enable_deepseek_v4_cache:
                if enable_prefix_caching:
                    raise ValueError(
                        "DeepSeek V4 heterogeneous cache requires prefix caching disabled"
                    )
                if block_size != 32:
                    raise ValueError(
                        "DeepSeek V4 heterogeneous cache requires block_size=32"
                    )
                # The Ascend compressor uses physical page 0 as padding.
                self.cache_manager = SlidingWindowBlockManager(
                    num_blocks, block_size, 128, reserve_null_block=True
                )
                self.swa_cache_manager = self.cache_manager
                self.ratio4_cache_manager = BlockManager(
                    num_blocks, block_size * 4, reserve_null_block=True
                )
                self.ratio128_cache_manager = BlockManager(
                    num_blocks, block_size * 128, reserve_null_block=True
                )
                state4_block_size = int(
                    os.getenv("INFINILM_DSV4_STATE4_BLOCK_SIZE", "4")
                )
                state128_block_size = int(
                    os.getenv("INFINILM_DSV4_STATE128_BLOCK_SIZE", "8")
                )
                if block_size % state4_block_size or block_size % state128_block_size:
                    raise ValueError(
                        "DeepSeek V4 state block sizes must divide block_size"
                    )
                state_blocks = int(
                    os.getenv("INFINILM_DSV4_STATE_BLOCKS", str(num_blocks))
                )
                self._compact_v4_state = state_blocks != num_blocks
                if self._compact_v4_state:
                    # Reserve a null page, a full scheduling step, and the largest
                    # live window plus a partially occupied page for every row.
                    step = max(max_num_batched_tokens, chunked_prefill_size or 0)
                    required = step + max_batch_size * (128 + block_size) + block_size
                    if (
                        not chunked_prefill_size
                        or connector is not None
                        or nsa_owner_pool_epoch is not None
                        or state_blocks > num_blocks
                        or state_blocks * block_size < required
                    ):
                        raise ValueError(
                            "DeepSeek V4 state pool must cover chunked prefill and active windows"
                        )
                self.state4_cache_manager = SlidingWindowBlockManager(
                    state_blocks * (block_size // state4_block_size),
                    state4_block_size,
                    8,
                    reserve_null_block=True,
                )
                self.state128_cache_manager = SlidingWindowBlockManager(
                    state_blocks * (block_size // state128_block_size),
                    state128_block_size,
                    128,
                    reserve_null_block=True,
                )
            self.has_mamba_cache = has_mamba_cache
            # Linear-attention state snapshots keyed by prefix block hash: a
            # Sizing, reservation, capability gating, slot -> tail-row
            # conversion, warn-once and stats all live in the mamba module's
            # factory; (None, None) simply disables snapshot reuse (mamba
            # requests then skip KV prefix reuse entirely - see
            # _truncate_mamba_prefill_hit).
            (
                self.mamba_cache_manager,
                self.mamba_snapshot_pool,
            ) = build_mamba_caches(
                has_mamba_cache=has_mamba_cache,
                enable_prefix_caching=enable_prefix_caching,
                supports_snapshots=has_linear_attention_layers,
                num_mamba_cache_blocks=num_mamba_cache_blocks,
                num_blocks=num_blocks,
                block_size=block_size,
                copy_rows=self._copy_mamba_rows,
            )
            if self.mamba_snapshot_pool is not None:
                self.cache_manager.snapshot_evict_hook = self._on_mamba_snapshot_evicted
            # Engine callback copying state rows between mamba rows; injected
            # by the engine once the model is ready (None until then).
            self.mamba_state_copier = None
            self.speculative_cache_ops = SpeculativeCacheOps(self)
            self.block_size = block_size
            self.max_num_batched_tokens = max_num_batched_tokens
            # vLLM-style periodic throughput / cache-hit logging; counters,
            # the rolling hit-rate window and the idle gate live in the stats
            # module (scheduler_stats.SchedulerStats).
            self._stats = SchedulerStats(prefix_caching_enabled=enable_prefix_caching)
            self._decode_query_budget = decode_query_budget
            self._decode_lookahead_tokens = decode_lookahead_tokens
            self._decode_admission_sequence = 0
            self._decode_priority = {}
            self._paused_running_requests: List[InferenceRequest] = []
            self._kv_admission_reserve_blocks = (
                max(4, self.max_batch_size // 4)
                if self.cache_manager.num_blocks >= 4 * self.max_batch_size
                else 0
            )
            self.connector = connector
            self.enable_prefix_caching = enable_prefix_caching
            self._incremental_deepseek_v4_kv = (
                enable_deepseek_v4_cache
                and connector is None
                and os.environ.get("INFINILM_DSV4_INCREMENTAL_KV") == "1"
            )
            self._preempted_v4: deque[InferenceRequest] = deque()
            self._pack_deepseek_v4_prefill = enable_deepseek_v4_cache and (
                os.environ.get("INFINILM_DSV4_PACK_CHUNKED_PREFILL") == "1"
            )
            # Chunked prefill: cap one request's prefill step at this many
            # tokens (block aligned). 0 disables chunking, preserving the
            # "a single request always makes progress" behavior. Disabled
            # with KV connectors and NSA, whose resume paths assume whole
            # -prompt prefills.
            self.chunked_prefill_size = None
            if chunked_prefill_size and (
                connector is not None or nsa_owner_pool_epoch is not None
            ):
                logger.warning(
                    "chunked_prefill_size disabled: incompatible with "
                    "KV connectors and NSA owner pools"
                )
                chunked_prefill_size = 0
            if chunked_prefill_size:
                if chunked_prefill_size < block_size:
                    raise ValueError(
                        f"chunked_prefill_size must be >= block_size "
                        f"({block_size}), got {chunked_prefill_size}"
                    )
                # Intermediate chunks must end at a page boundary so the next
                # step can extend the cached block table.
                chunked_prefill_size = min(
                    chunked_prefill_size // block_size * block_size,
                    max_num_batched_tokens // block_size * block_size,
                )
                if chunked_prefill_size < block_size:
                    raise ValueError(
                        f"max_num_batched_tokens ({max_num_batched_tokens}) "
                        f"must be >= block_size ({block_size}) to use "
                        "chunked prefill"
                    )
                self.chunked_prefill_size = chunked_prefill_size
            if enable_mixed_batching and connector is not None:
                logger.warning(
                    "--enable-mixed-batching disabled because a KV connector is configured; "
                    "using separate prefill and decode batches"
                )
                enable_mixed_batching = False
            self.enable_mixed_batching = enable_mixed_batching
            if self.enable_mixed_batching and (
                has_mamba_cache or nsa_owner_pool_epoch is not None
            ):
                raise ValueError(
                    "mixed batching requires standard local paged attention"
                )
            # A whole prompt deferred by decode tokens gets the first row next time.
            # Like other dequeued requests it is already owned by _active_requests.
            self._whole_prefill_retry: InferenceRequest | None = None
            # The separate-batch policy alternates between
            # prefill and decode batches so a long chunked prompt
            # cannot starve decode work already in the running queue.
            self._last_batch_was_prefill = False
    else:

        def __init__(
            self,
            max_batch_size: int = 16,
            num_blocks: int = 512,
            block_size: int = 256,
            max_num_batched_tokens: int = 1024,
            connector=None,
            has_mamba_cache: bool = False,
            has_linear_attention_layers: bool = False,
            num_mamba_cache_blocks: int | None = None,
            enable_prefix_caching: bool = True,
            nsa_owner_pool_epoch: int | None = None,
            chunked_prefill_size: int = 0,
            enable_mixed_batching: bool = False,
            max_model_len: int | None = None,
        ):
            if nsa_owner_pool_epoch is not None and (
                connector is not None or has_mamba_cache
            ):
                raise ValueError(
                    "NSA owner slice excludes connectors and recurrent cache"
                )
            self.waiting_queue = janus.Queue()
            self.running_queue = janus.Queue()
            self.max_batch_size = max_batch_size
            self.prefill_coalesce_ms = int(os.getenv("INFINILM_PREFILL_COALESCE_MS", "0"))
            if not 0 <= self.prefill_coalesce_ms <= 1000:
                raise ValueError("INFINILM_PREFILL_COALESCE_MS must be between 0 and 1000")
            if max_model_len is not None and max_model_len <= 0:
                raise ValueError("max_model_len must be positive")
            self.max_model_len = max_model_len

            self.finished_receiving_kv_req_ids: set[str] = set()
            self.failed_receiving_kv_req_ids: set[str] = set()
            self.pending_free_blocks: dict[str, list[int]] = {}
            self.pending_kv_decode_blocks: int = 0
            self.remote_kv_requests: dict[str, InferenceRequest] = {}
            # Only live requests are retained; remote pending pages remain keyed by
            # request ID until their connector event arrives.
            self._active_requests: dict[str, InferenceRequest] = {}
            self._dequeued_request: InferenceRequest | None = None
            self._scheduler_thread_id: int | None = None
            self._completion_failed = False
            self._nsa_pending_handoff = None

            self._nsa_owner_clock = (
                OwnerClock(nsa_owner_pool_epoch)
                if nsa_owner_pool_epoch is not None
                else None
            )
            self.cache_manager = BlockManager(
                num_blocks=num_blocks,
                block_size=block_size,
                **(
                    {"nsa_owner_clock": self._nsa_owner_clock}
                    if self._nsa_owner_clock is not None
                    else {}
                ),
            )
            self.has_mamba_cache = has_mamba_cache
            # Linear-attention state snapshots keyed by prefix block hash: a
            # Sizing, reservation, capability gating, slot -> tail-row
            # conversion, warn-once and stats all live in the mamba module's
            # factory; (None, None) simply disables snapshot reuse (mamba
            # requests then skip KV prefix reuse entirely - see
            # _truncate_mamba_prefill_hit).
            (
                self.mamba_cache_manager,
                self.mamba_snapshot_pool,
            ) = build_mamba_caches(
                has_mamba_cache=has_mamba_cache,
                enable_prefix_caching=enable_prefix_caching,
                supports_snapshots=has_linear_attention_layers,
                num_mamba_cache_blocks=num_mamba_cache_blocks,
                num_blocks=num_blocks,
                block_size=block_size,
                copy_rows=self._copy_mamba_rows,
            )
            if self.mamba_snapshot_pool is not None:
                self.cache_manager.snapshot_evict_hook = self._on_mamba_snapshot_evicted
            # Engine callback copying state rows between mamba rows; injected
            # by the engine once the model is ready (None until then).
            self.mamba_state_copier = None
            self.speculative_cache_ops = SpeculativeCacheOps(self)
            self.block_size = block_size
            self.max_num_batched_tokens = max_num_batched_tokens
            # vLLM-style periodic throughput / cache-hit logging; counters,
            # the rolling hit-rate window and the idle gate live in the stats
            # module (scheduler_stats.SchedulerStats).
            self._stats = SchedulerStats(prefix_caching_enabled=enable_prefix_caching)
            self._decode_admission_sequence = 0
            self._decode_priority = {}
            self._paused_running_requests: List[InferenceRequest] = []
            self._kv_admission_reserve_blocks = (
                max(4, self.max_batch_size // 4)
                if self.cache_manager.num_blocks >= 4 * self.max_batch_size
                else 0
            )
            self.connector = connector
            self.enable_prefix_caching = enable_prefix_caching
            # Chunked prefill: cap one request's prefill step at this many
            # tokens (block aligned). 0 disables chunking, preserving the
            # "a single request always makes progress" behavior. Disabled
            # with KV connectors and NSA, whose resume paths assume whole
            # -prompt prefills.
            self.chunked_prefill_size = None
            if chunked_prefill_size and (
                connector is not None or nsa_owner_pool_epoch is not None
            ):
                logger.warning(
                    "chunked_prefill_size disabled: incompatible with "
                    "KV connectors and NSA owner pools"
                )
                chunked_prefill_size = 0
            if chunked_prefill_size:
                if chunked_prefill_size < block_size:
                    raise ValueError(
                        f"chunked_prefill_size must be >= block_size "
                        f"({block_size}), got {chunked_prefill_size}"
                    )
                # Intermediate chunks must end at a page boundary so the next
                # step can extend the cached block table.
                chunked_prefill_size = min(
                    chunked_prefill_size // block_size * block_size,
                    max_num_batched_tokens // block_size * block_size,
                )
                if chunked_prefill_size < block_size:
                    raise ValueError(
                        f"max_num_batched_tokens ({max_num_batched_tokens}) "
                        f"must be >= block_size ({block_size}) to use "
                        "chunked prefill"
                    )
                self.chunked_prefill_size = chunked_prefill_size
            if enable_mixed_batching and connector is not None:
                logger.warning(
                    "--enable-mixed-batching disabled because a KV connector is configured; "
                    "using separate prefill and decode batches"
                )
                enable_mixed_batching = False
            self.enable_mixed_batching = enable_mixed_batching
            if self.enable_mixed_batching and (
                has_mamba_cache or nsa_owner_pool_epoch is not None
            ):
                raise ValueError(
                    "mixed batching requires standard local paged attention"
                )
            # A whole prompt deferred by decode tokens gets the first row next time.
            # Like other dequeued requests it is already owned by _active_requests.
            self._whole_prefill_retry: InferenceRequest | None = None
            # The separate-batch policy alternates between
            # prefill and decode batches so a long chunked prompt
            # cannot starve decode work already in the running queue.
            self._last_batch_was_prefill = False

    def add_request(self, request: InferenceRequest):
        if request is not None:
            if (
                getattr(self, "max_model_len", None) is not None
                and request.get_prompt_length() + request.sampling_params.max_tokens
                > self.max_model_len
            ):
                raise ValueError("prompt and requested generation exceed max_model_len")
            if self._completion_failed:
                raise RuntimeError(
                    "paged scheduler cannot accept after a failed completion"
                )
            # add_request is a producer-side method. It only protects this
            # object's single submission; ID ownership is claimed on the
            # scheduler thread when the queue is consumed.
            with request._terminal_lock:
                if (
                    request._paged_submitted
                    or request._paged_completion_state is not None
                    or request.is_finished()
                    or request.is_aborted()
                    or request.status != RequestStatus.WAITING
                ):
                    raise ValueError("paged scheduler requires a new waiting request")
                # Advisory producer-side rejection. _claim_request repeats the
                # check on the single consumer thread, closing the race with
                # a concurrent completion or another queued producer.
                if (
                    request.request_id in self._active_requests
                    or request.request_id in self.pending_free_blocks
                ):
                    raise ValueError("paged request ID still owns cache resources")
                # TODO: Remove the multimodal exclusion once media-aware prefix
                # hashing and model-side cache-boundary handling are supported.
                request.initialize_block_hashes(
                    self.block_size,
                    self.enable_prefix_caching and not request.has_multimodal_inputs,
                )
                request._paged_submitted = True
                try:
                    self.waiting_queue.sync_q.put_nowait(request)
                except BaseException:
                    request._paged_submitted = False
                    raise

    def _ensure_scheduler_thread(self) -> None:
        """All cache/connector mutations run on one scheduler consumer thread."""
        thread_id = threading.get_ident()
        if self._scheduler_thread_id is None:
            self._scheduler_thread_id = thread_id
        elif self._scheduler_thread_id != thread_id:
            self._completion_failed = True
            raise RuntimeError("paged scheduler resource mutation changed thread")
        if self._completion_failed:
            raise RuntimeError("paged scheduler stopped after failed completion")
        self.speculative_cache_ops.assert_idle()

    def _claim_request(self, request: InferenceRequest) -> None:
        owner = self._active_requests.get(request.request_id)
        if (
            not request._paged_submitted
            or request._paged_completion_state not in (None, "active")
            or request.request_id in self.pending_free_blocks
            or (owner is not None and owner is not request)
        ):
            self._completion_failed = True
            raise RuntimeError(
                "paged request ID or object has conflicting resource ownership"
            )
        if owner is None and self._nsa_owner_clock is not None:
            claim_first(self._nsa_owner_clock, request)
        self._active_requests[request.request_id] = request
        request._paged_completion_state = "active"

    def _publish_nsa_handoff(self, output: SchedulerOutput) -> SchedulerOutput:
        """One current managed handoff; not a native ownership credential."""
        if self._nsa_owner_clock is None:
            return output
        if self._nsa_pending_handoff is not None or output.nsa_owner is None:
            raise RuntimeError("NSA managed handoff is missing or already pending")
        self._nsa_pending_handoff = (
            output,
            output.nsa_owner,
            tuple(output.scheduled_requests),
            output.is_prefill,
        )
        return output

    def take_nsa_owner_batch(self, output: SchedulerOutput):
        """Managed consumer checks against the ACTUAL live Scheduler authority.

        This only guards the bound Python route. Public native DTO inputs still
        have no Scheduler provenance check. Private Python state is trusted.
        """
        self._ensure_scheduler_thread()
        handoff = self._nsa_pending_handoff
        if self._nsa_owner_clock is None or handoff is None or handoff[0] is not output:
            raise RuntimeError(
                "NSA output was not published by this Scheduler or was already consumed"
            )
        _, batch, requests, is_prefill = handoff
        actual = output.scheduled_requests
        if (
            output.nsa_owner is not batch
            or output.is_prefill != is_prefill
            or output.num_requests != len(requests)
            or len(actual) != len(requests)
            or any(a is not b for a, b in zip(actual, requests))
        ):
            raise RuntimeError("NSA published batch was replaced or reordered")
        # Cancellation after publication does not revoke live ownership.
        # Execute this bounded batch; existing step handles abort after return.
        for request in requests:
            if (
                self._active_requests.get(request.request_id) is not request
                or not request._paged_submitted
                or request._paged_completion_state != "active"
                or request.request_id in self.pending_free_blocks
            ):
                raise RuntimeError("NSA batch lacks current live request ownership")
        live = capture_owner_batch(self.cache_manager, requests, is_prefill)
        if live != batch:
            raise RuntimeError(
                "NSA live request/page/slot authority changed after publication"
            )
        # Consume before processor/native submission. A retry cannot reuse this
        # current handoff; no history, event queue, registry or completion claim.
        self._nsa_pending_handoff = None
        return batch

    if _v4_profile in ("channel_int8", "packed_int4"):

        def _prefill_batch_full(
            self,
            current_num_batched_tokens: int,
            num_tokens_this_step: int,
            num_scheduled_requests: int,
        ) -> bool:
            """Limit prefill by the token budget."""
            if num_scheduled_requests == 0:
                return False
            return (
                current_num_batched_tokens + num_tokens_this_step
                > self.max_num_batched_tokens
            )
    else:

        def _exceeds_token_budget(
            self,
            current_num_batched_tokens: int,
            num_tokens_this_step: int,
            num_scheduled_requests: int,
        ) -> bool:
            """Return True when adding this request should be deferred for token budget.

            A single request is always allowed to make progress, even if it is larger
            than max_num_batched_tokens.
            """
            if num_scheduled_requests == 0:
                return False
            return (
                current_num_batched_tokens + num_tokens_this_step
                > self.max_num_batched_tokens
            )

    def schedule(self) -> Optional[SchedulerOutput]:
        """Schedule and return batch of requests to execute."""
        self._ensure_scheduler_thread()
        if self._nsa_owner_clock is not None and self._nsa_pending_handoff is not None:
            raise RuntimeError(
                "NSA previous managed batch must be consumed before another schedule"
            )
        self._paused_running_requests.sort(
            key=lambda req: self._decode_priority.get(req.request_id, float("inf"))
        )
        while (
            self._paused_running_requests
            and self.running_queue.sync_q.qsize() < self.max_batch_size
        ):
            req = self._paused_running_requests.pop(0)
            if req.is_finished():
                self.complete_requests([req])
            else:
                self.running_queue.sync_q.put_nowait(req)

        deferred_requests = []
        scheduled_requests = []
        seen_request_objects = set()
        retry_whole = self._whole_prefill_retry is not None
        if _v4_profile == "dynamic_offset":
            preempted_before_decode = len(self._preempted_v4)
        if self.enable_mixed_batching and not retry_whole:
            if _v4_profile == "dynamic_offset":
                self._schedule_running(
                    scheduled_requests,
                    seen_request_objects,
                    min(
                        self.max_batch_size,
                        self.max_num_batched_tokens // self._decode_query_budget,
                    ),
                )
            else:
                self._schedule_running(
                    scheduled_requests,
                    seen_request_objects,
                    min(self.max_batch_size, self.max_num_batched_tokens),
                )
        num_decode_requests = len(scheduled_requests)
        if _v4_profile in ("channel_int8", "packed_int4"):
            current_num_batched_tokens = num_decode_requests
            # These decode rows have left the running queue. Admission must still
            # reserve their remaining KV pages when admitting a new prefill.
            current_prefill_extra_blocks = sum(
                self._get_remaining_kv_blocks(req) for req in scheduled_requests
            )

            running_decode_blocks = None

            # Alternate phases even without chunking so continuous arrivals cannot
            # indefinitely delay running requests or completed remote transfers.
            # Serial requests keep the current owner until it finishes.
            ready_remote = self.remote_kv_requests.keys() & (
                self.finished_receiving_kv_req_ids | self.failed_receiving_kv_req_ids
            )
            has_running = self.running_queue.sync_q.qsize() > 0
            skip_waiting = (self.serial_requests and has_running) or (
                self._last_batch_was_prefill
                and (has_running or bool(ready_remote))
                and (
                    self._mtp_burst_limit == 1
                    or ready_remote
                    or self.remote_kv_requests
                    or self._mtp_prefills >= self._mtp_burst_limit
                    or self.running_queue.sync_q.qsize()
                    + self.waiting_queue.sync_q.qsize()
                    > self.max_batch_size
                )
            )

            if self.enable_mixed_batching:
                skip_waiting = False
            elif not self.enable_deepseek_v4_mtp:
                skip_waiting = (
                    self.chunked_prefill_size is not None
                    and self._last_batch_was_prefill
                    and has_running
                )
            elif not self.serial_requests:
                waiting_priority = self.waiting_queue.peek_priority()
                running_priority = self.running_queue.peek_priority()
                if (
                    waiting_priority is not None
                    and running_priority is not None
                    and waiting_priority != running_priority
                ):
                    skip_waiting = running_priority < waiting_priority

            # Process Waiting queue (prefill phase)
            waiting_to_inspect = (
                0 if skip_waiting else self.waiting_queue.sync_q.qsize()
            )
        elif _v4_profile == "dynamic_offset":
            current_num_batched_tokens = num_decode_requests * self._decode_query_budget
            decode_lookahead = ()
            if self._incremental_deepseek_v4_kv and self._decode_lookahead_tokens:
                decode_lookahead = tuple(
                    sum(
                        (req.get_total_length() + self._decode_lookahead_tokens - 1)
                        // manager.block_size
                        - (req.get_total_length() - 1) // manager.block_size
                        for req in scheduled_requests
                    )
                    for manager, _ in self._deepseek_v4_cache_groups()
                )
            # These decode rows have left the running queue. Admission must still
            # reserve their remaining KV pages when admitting a new prefill.
            current_prefill_extra_blocks = sum(
                self._get_prefill_extra_blocks(req) for req in scheduled_requests
            )

            # With chunked prefill enabled, a long prompt is split
            # over several prefill batches. Always returning the
            # prefill batch first would delay every running decode
            # by one step per chunk. Alternate: after a prefill
            # batch, run decode first if any decode work exists.
            skip_waiting = (
                self.chunked_prefill_size is not None
                and not self.enable_mixed_batching
                and self._last_batch_was_prefill
                and self.running_queue.sync_q.qsize() > 0
            )

            # Process Waiting queue (prefill phase)
            waiting_to_inspect = (
                0
                if skip_waiting or len(self._preempted_v4) > preempted_before_decode
                else self.waiting_queue.sync_q.qsize() + len(self._preempted_v4)
            )
        else:
            current_num_batched_tokens = num_decode_requests
            # These decode rows have left the running queue. Admission must still
            # reserve their remaining KV pages when admitting a new prefill.
            current_prefill_extra_blocks = sum(
                self._get_prefill_extra_blocks(req) for req in scheduled_requests
            )

            # With chunked prefill enabled, a long prompt is split
            # over several prefill batches. Always returning the
            # prefill batch first would delay every running decode
            # by one step per chunk. Alternate: after a prefill
            # batch, run decode first if any decode work exists.
            skip_waiting = (
                self.chunked_prefill_size is not None
                and not self.enable_mixed_batching
                and self._last_batch_was_prefill
                and self.running_queue.sync_q.qsize() > 0
            )

            # Coalesce a burst only on an idle engine.
            if (
                self.prefill_coalesce_ms
                and not scheduled_requests
                and not retry_whole
                and self.running_queue.sync_q.empty()
                and not self._paused_running_requests
                and 0 < self.waiting_queue.sync_q.qsize() < self.max_batch_size
            ):
                time.sleep(self.prefill_coalesce_ms / 1000)

            # Process Waiting queue (prefill phase)
            waiting_to_inspect = (
                0 if skip_waiting else self.waiting_queue.sync_q.qsize()
            )
        if retry_whole:
            waiting_to_inspect += 1
        while (
            waiting_to_inspect > 0
            and len(scheduled_requests) < self.max_batch_size
            and current_num_batched_tokens < self.max_num_batched_tokens
        ):
            waiting_to_inspect -= 1
            if _v4_profile == "dynamic_offset":
                try:
                    if self._whole_prefill_retry is not None:
                        req = self._whole_prefill_retry
                        self._whole_prefill_retry = None
                    elif self._preempted_v4:
                        req = self._preempted_v4.popleft()
                    else:
                        req = self.waiting_queue.sync_q.get_nowait()
                    self._dequeued_request = req
                except queue.Empty:
                    break
            else:
                try:
                    if self._whole_prefill_retry is not None:
                        req = self._whole_prefill_retry
                        self._whole_prefill_retry = None
                    else:
                        req = self.waiting_queue.sync_q.get_nowait()
                    self._dequeued_request = req
                except queue.Empty:
                    break
            if id(req) in seen_request_objects:
                self._completion_failed = True
                raise RuntimeError("paged request appeared twice in one schedule")
            seen_request_objects.add(id(req))
            self._claim_request(req)
            self._dequeued_request = None
            if _v4_profile in ("channel_int8", "packed_int4"):
                # Skip requests that were already finished (e.g., timed out/canceled while waiting)
                if (
                    self._on_aborted_request is not None
                    and req.is_aborted()
                    and not req.is_finished()
                ):
                    self._on_aborted_request(req)
            # Skip requests that were already finished (e.g., timed out/canceled while waiting)
            if req.is_finished():
                self.complete_requests([req])
                continue

            # Prompt-heavy and long-output requests retain the original global
            # running cap. Only compact requests may prefill early and pause
            # before decode; larger admissions increase cache pressure.
            if (
                self.chunked_prefill_size is None
                and req.num_computed_tokens == 0
                and self.running_queue.sync_q.qsize() + len(scheduled_requests)
                >= self.max_batch_size
            ):
                if _v4_profile == "dynamic_offset":
                    request_blocks = (
                        req.get_prefill_length()
                        + req.sampling_params.max_tokens
                        + self.block_size
                        - 1
                    ) // self.block_size
                    prompt_blocks = (
                        req.get_prefill_length() + self.block_size - 1
                    ) // self.block_size
                else:
                    request_blocks = (
                        req.get_prompt_length()
                        + req.sampling_params.max_tokens
                        + self.block_size
                        - 1
                    ) // self.block_size
                    prompt_blocks = (
                        req.get_prompt_length() + self.block_size - 1
                    ) // self.block_size
                prompt_heavy = prompt_blocks > 1
                long_output = request_blocks > max(1, self.max_batch_size // 3)
                if prompt_heavy:
                    admission_target = self.max_batch_size
                elif long_output:
                    usable_blocks = (
                        self.cache_manager.num_blocks
                        - self._kv_admission_reserve_blocks
                    )
                    admission_target = min(
                        self.max_batch_size + 4,
                        max(
                            self.max_batch_size,
                            usable_blocks // request_blocks,
                        ),
                    )
                else:
                    admission_target = self.max_batch_size
                admitted_requests = len(self._decode_priority) + len(scheduled_requests)
                if (
                    prompt_heavy or long_output
                ) and admitted_requests >= admission_target:
                    deferred_requests.append(req)
                    break
            if _v4_profile in ("channel_int8", "packed_int4"):
                if req.num_computed_tokens == 0:
                    if req.speculative_page_budget:
                        # Reserve logical headroom before prefill gives this request
                        # an owner and pages. Existing owners must be able to finish
                        # together even if all of them reach their longest suffix.
                        active_pages = sum(
                            other.speculative_page_budget
                            for other in self._active_requests.values()
                            if other is not req and other.block_table
                        )
                        if (
                            active_pages + req.speculative_page_budget
                            > self.cache_manager.num_blocks
                        ):
                            deferred_requests.append(req)
                            continue
                    if self.has_mamba_cache:
                        # A hybrid request may only reuse a KV prefix up to a
                        # block boundary whose recurrent state snapshot exists:
                        # the snapshot restores the linear-attention rows so the
                        # resumed prefill starts from the cached boundary. The
                        # manager owns truncation here and restore after the
                        # state row is allocated; a None manager (unsupported
                        # model) drops the hit entirely.
                        cached_block_table, num_local_computed_tokens = (
                            self._truncate_mamba_prefill_hit(req)
                        )
                    else:
                        # Plain KV prefix reuse: no recurrent state to restore.
                        if self.enable_prefix_caching:
                            (
                                cached_block_table,
                                num_local_computed_tokens,
                            ) = self.cache_manager.get_computed_blocks(
                                req.block_hashes, req.get_prompt_length() - 1
                            )
                        else:
                            cached_block_table = []
                            num_local_computed_tokens = 0
                    if self.enable_prefix_caching:
                        self._stats.record_prefix_query(
                            req.get_prompt_length(), num_local_computed_tokens
                        )
                    if self.connector is not None and not self.has_mamba_cache:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                req, num_local_computed_tokens
                            )
                        )
                        num_external_computed_tokens = ext_tokens
                    else:
                        # Recurrent state never crosses the KV connector (it has
                        # no channel for it), so a mamba request must prefill
                        # locally even under PD disaggregation.
                        load_kv_async = False
                        num_external_computed_tokens = 0

                    available_cached_tokens = (
                        num_local_computed_tokens + num_external_computed_tokens
                    )
                    num_computed_tokens = min(
                        available_cached_tokens,
                        max(req.get_prompt_length() - 1, 0),
                    )
                    num_new_tokens = req.get_prompt_length() - num_computed_tokens

                    # Chunked prefill: cap this step's tokens at the
                    # chunk size (block aligned). The rest of the prompt
                    # is scheduled in later steps; blocks allocated here
                    # stay referenced by the request, so a resumed chunk
                    # attends to the KV of earlier chunks.
                    num_scheduled_tokens = None
                    if not load_kv_async and not req.has_multimodal_inputs:
                        size = self._prefill_step_size(
                            num_new_tokens, current_num_batched_tokens
                        )
                        if size < num_new_tokens:
                            num_scheduled_tokens = size
                    # Early token budget check: skip can_accept_request and allocate_slots
                    # for requests that would exceed the per-schedule token budget.
                    if not load_kv_async:
                        num_tokens_this_step = (
                            num_scheduled_tokens
                            if num_scheduled_tokens is not None
                            else req.get_prompt_length() - num_computed_tokens
                        )
                        if self._prefill_batch_full(
                            current_num_batched_tokens,
                            num_tokens_this_step,
                            len(scheduled_requests),
                        ):
                            if num_local_computed_tokens > 0:
                                self.cache_manager.free_blocks(cached_block_table)
                            if (
                                num_decode_requests
                                and self.chunked_prefill_size is None
                            ):
                                self._whole_prefill_retry = req
                            else:
                                deferred_requests.append(req)
                            break

                    if (
                        running_decode_blocks is None
                        and self.connector is None
                        and self.mamba_cache_manager is None
                    ):
                        running_decode_blocks = self._get_running_decode_blocks()

                    if not self.can_accept_request(
                        req,
                        num_local_computed_tokens,
                        current_prefill_extra_blocks,
                        running_decode_blocks=running_decode_blocks,
                    ):
                        logger.debug(
                            "Insufficient KV cache blocks for request %s, deferring.",
                            req.request_id,
                        )

                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        # Keep scanning: a queued chunked resume behind
                        # this request may still fit, and blocking the
                        # head would deadlock chunked requests that
                        # already hold blocks.
                        continue

                    allocation = self.cache_manager.allocate_slots(
                        num_scheduled_tokens
                        if num_scheduled_tokens is not None
                        else num_new_tokens,
                        num_computed_tokens=num_computed_tokens,
                        cached_block_table=cached_block_table,
                    )

                    if allocation is None:
                        logger.warning(
                            "Failed to allocate KV cache blocks for request: %s",
                            req.request_id,
                        )
                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        break
                    req_blocks, slot_mapping = allocation

                    if self.has_mamba_cache and req.mamba_cache_index is None:
                        req.mamba_cache_index = self.mamba_cache_manager.allocate()
                        if req.mamba_cache_index is None:
                            self.cache_manager.free_blocks(req_blocks)
                            logger.warning(
                                "Insufficient mamba cache rows for request %s, deferring.",
                                req.request_id,
                            )
                            deferred_requests.append(req)
                            break
                        # Cache hit: restore the prefix snapshot into the fresh
                        # row so the resumed prefill starts from the cached
                        # recurrent state, before any forward reads the row.
                        self._restore_mamba_hit(req, num_local_computed_tokens)

                    req.block_table = req_blocks
                    req.slot_mapping = slot_mapping
                    req.num_blocks = len(req_blocks)
                    req.num_local_cached_tokens = (
                        num_local_computed_tokens
                        if load_kv_async
                        else num_computed_tokens
                    )
                    req.num_cache_indexed_blocks = len(cached_block_table)
                    req.num_computed_tokens = num_computed_tokens
                    req.num_scheduled_tokens = num_scheduled_tokens
                    req.chunked_prefill_pending = num_scheduled_tokens is not None and (
                        num_computed_tokens + num_scheduled_tokens
                        < req.get_prompt_length()
                    )

                    if self.connector is not None:
                        self.connector.update_state_after_alloc(
                            req,
                            req.block_table,
                            num_external_computed_tokens,
                            self.block_size,
                        )
                elif req.chunked_prefill_pending:
                    # Resume a chunked prefill: extend the request's
                    # block table for the next chunk. Blocks held from
                    # earlier chunks keep their KV, so later chunks
                    # attend to the full prefix. The mamba recurrent
                    # state row written by the previous chunk is picked
                    # up by the processor via num_local_cached_tokens.
                    load_kv_async = False
                    computed_start = req.num_computed_tokens
                    remaining = req.get_prompt_length() - computed_start
                    num_scheduled = self._prefill_step_size(
                        remaining, current_num_batched_tokens
                    )
                    if self._prefill_batch_full(
                        current_num_batched_tokens,
                        num_scheduled,
                        len(scheduled_requests),
                    ):
                        deferred_requests.append(req)
                        break
                    allocation = self.cache_manager.allocate_slots(
                        num_scheduled,
                        num_computed_tokens=computed_start,
                        cached_block_table=req.block_table,
                    )
                    if allocation is None:
                        logger.warning(
                            "Failed to allocate KV cache blocks for "
                            "chunked request %s, deferring.",
                            req.request_id,
                        )
                        deferred_requests.append(req)
                        # Same head-of-line reasoning as the
                        # can_accept_request defer: a resume that
                        # cannot grow must not block chunked
                        # resumes behind it that can.
                        continue
                    req.block_table, req.slot_mapping = allocation
                    req.num_blocks = len(req.block_table)
                    req.num_local_cached_tokens = computed_start
                    req.num_scheduled_tokens = num_scheduled
                    req.chunked_prefill_pending = (
                        computed_start + num_scheduled < req.get_prompt_length()
                    )
                else:
                    load_kv_async = False
                    num_tokens_this_step = (
                        req.get_prompt_length() - req.num_local_cached_tokens
                    )
                    if self._prefill_batch_full(
                        current_num_batched_tokens,
                        num_tokens_this_step,
                        len(scheduled_requests),
                    ):
                        deferred_requests.append(req)
                        break
                    self.commit_computed_tokens(req, req.num_computed_tokens)
            elif _v4_profile == "dynamic_offset":
                if req.num_computed_tokens == 0:
                    if self.has_mamba_cache:
                        # A hybrid request may only reuse a KV prefix up to a
                        # block boundary whose recurrent state snapshot exists:
                        # the snapshot restores the linear-attention rows so the
                        # resumed prefill starts from the cached boundary. The
                        # manager owns truncation here and restore after the
                        # state row is allocated; a None manager (unsupported
                        # model) drops the hit entirely.
                        cached_block_table, num_local_computed_tokens = (
                            self._truncate_mamba_prefill_hit(req)
                        )
                    else:
                        # Plain KV prefix reuse: no recurrent state to restore.
                        if self.enable_prefix_caching:
                            (
                                cached_block_table,
                                num_local_computed_tokens,
                            ) = self.cache_manager.get_computed_blocks(
                                req.block_hashes, req.get_prefill_length() - 1
                            )
                        else:
                            cached_block_table = []
                            num_local_computed_tokens = 0
                    if self.enable_prefix_caching:
                        self._stats.record_prefix_query(
                            req.get_prompt_length(), num_local_computed_tokens
                        )
                    if self.connector is not None and not self.has_mamba_cache:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                req, num_local_computed_tokens
                            )
                        )
                        num_external_computed_tokens = ext_tokens
                    else:
                        # Recurrent state never crosses the KV connector (it has
                        # no channel for it), so a mamba request must prefill
                        # locally even under PD disaggregation.
                        load_kv_async = False
                        num_external_computed_tokens = 0

                    available_cached_tokens = (
                        num_local_computed_tokens + num_external_computed_tokens
                    )
                    num_computed_tokens = min(
                        available_cached_tokens,
                        max(req.get_prefill_length() - 1, 0),
                    )
                    num_new_tokens = req.get_prefill_length() - num_computed_tokens

                    # Chunked prefill: cap this step's tokens at the
                    # chunk size (block aligned). The rest of the prompt
                    # is scheduled in later steps; blocks allocated here
                    # stay referenced by the request, so a resumed chunk
                    # attends to the KV of earlier chunks.
                    num_scheduled_tokens = None
                    if not load_kv_async and not req.has_multimodal_inputs:
                        size = self._prefill_step_size(
                            num_new_tokens, current_num_batched_tokens
                        )
                        if size < num_new_tokens:
                            num_scheduled_tokens = size
                    # Early token budget check: skip can_accept_request and allocate_slots
                    # for requests that would exceed the per-schedule token budget.
                    if not load_kv_async:
                        num_tokens_this_step = (
                            num_scheduled_tokens
                            if num_scheduled_tokens is not None
                            else req.get_prefill_length() - num_computed_tokens
                        )
                        if self._exceeds_token_budget(
                            current_num_batched_tokens,
                            num_tokens_this_step,
                            len(scheduled_requests),
                        ):
                            if num_local_computed_tokens > 0:
                                self.cache_manager.free_blocks(cached_block_table)
                            if (
                                num_decode_requests
                                and self.chunked_prefill_size is None
                            ):
                                self._whole_prefill_retry = req
                            else:
                                deferred_requests.append(req)
                            break

                    if not self.can_accept_request(
                        req,
                        num_local_computed_tokens,
                        current_prefill_extra_blocks,
                    ):
                        logger.debug(
                            "Insufficient KV cache blocks for request %s, deferring.",
                            req.request_id,
                        )

                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        # Keep scanning: a queued chunked resume behind
                        # this request may still fit, and blocking the
                        # head would deadlock chunked requests that
                        # already hold blocks.
                        continue

                    allocation = (
                        self._allocate_deepseek_v4_slots(
                            req,
                            num_scheduled_tokens
                            if num_scheduled_tokens is not None
                            else num_new_tokens,
                            num_computed_tokens,
                            decode_lookahead,
                        )
                        if self.enable_deepseek_v4_cache
                        else self.cache_manager.allocate_slots(
                            num_scheduled_tokens
                            if num_scheduled_tokens is not None
                            else num_new_tokens,
                            num_computed_tokens=num_computed_tokens,
                            cached_block_table=cached_block_table,
                        )
                    )

                    if allocation is None:
                        logger.warning(
                            "Failed to allocate KV cache blocks for request: %s",
                            req.request_id,
                        )
                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        if self._incremental_deepseek_v4_kv:
                            continue
                        break
                    req_blocks, slot_mapping = allocation

                    if self.has_mamba_cache and req.mamba_cache_index is None:
                        req.mamba_cache_index = self.mamba_cache_manager.allocate()
                        if req.mamba_cache_index is None:
                            self.cache_manager.free_blocks(req_blocks)
                            logger.warning(
                                "Insufficient mamba cache rows for request %s, deferring.",
                                req.request_id,
                            )
                            deferred_requests.append(req)
                            break
                        # Cache hit: restore the prefix snapshot into the fresh
                        # row so the resumed prefill starts from the cached
                        # recurrent state, before any forward reads the row.
                        self._restore_mamba_hit(req, num_local_computed_tokens)

                    req.block_table = req_blocks
                    req.slot_mapping = slot_mapping
                    req.num_blocks = len(req_blocks)
                    req.num_local_cached_tokens = (
                        num_local_computed_tokens
                        if load_kv_async
                        else num_computed_tokens
                    )
                    req.num_cache_indexed_blocks = len(cached_block_table)
                    req.num_computed_tokens = num_computed_tokens
                    req.num_scheduled_tokens = num_scheduled_tokens
                    req.chunked_prefill_pending = num_scheduled_tokens is not None and (
                        num_computed_tokens + num_scheduled_tokens
                        < req.get_prefill_length()
                    )

                    if self.connector is not None:
                        self.connector.update_state_after_alloc(
                            req,
                            req.block_table,
                            num_external_computed_tokens,
                            self.block_size,
                        )
                elif req.chunked_prefill_pending:
                    # Resume a chunked prefill: extend the request's
                    # block table for the next chunk. Blocks held from
                    # earlier chunks keep their KV, so later chunks
                    # attend to the full prefix. The mamba recurrent
                    # state row written by the previous chunk is picked
                    # up by the processor via num_local_cached_tokens.
                    load_kv_async = False
                    computed_start = req.num_computed_tokens
                    remaining = req.get_prefill_length() - computed_start
                    num_scheduled = self._prefill_step_size(
                        remaining, current_num_batched_tokens
                    )
                    if self._exceeds_token_budget(
                        current_num_batched_tokens,
                        num_scheduled,
                        len(scheduled_requests),
                    ):
                        deferred_requests.append(req)
                        break
                    allocation = (
                        self._allocate_deepseek_v4_slots(
                            req, num_scheduled, computed_start, decode_lookahead
                        )
                        if self.enable_deepseek_v4_cache
                        else self.cache_manager.allocate_slots(
                            num_scheduled,
                            num_computed_tokens=computed_start,
                            cached_block_table=req.block_table,
                        )
                    )
                    if allocation is None:
                        logger.warning(
                            "Failed to allocate KV cache blocks for "
                            "chunked request %s, deferring.",
                            req.request_id,
                        )
                        deferred_requests.append(req)
                        # Same head-of-line reasoning as the
                        # can_accept_request defer: a resume that
                        # cannot grow must not block chunked
                        # resumes behind it that can.
                        continue
                    req.block_table, req.slot_mapping = allocation
                    req.num_blocks = len(req.block_table)
                    req.num_local_cached_tokens = computed_start
                    req.num_scheduled_tokens = num_scheduled
                    req.chunked_prefill_pending = (
                        computed_start + num_scheduled < req.get_prefill_length()
                    )
                else:
                    load_kv_async = False
                    num_tokens_this_step = (
                        req.get_prefill_length() - req.num_local_cached_tokens
                    )
                    if self._exceeds_token_budget(
                        current_num_batched_tokens,
                        num_tokens_this_step,
                        len(scheduled_requests),
                    ):
                        deferred_requests.append(req)
                        break
                    self.commit_computed_tokens(req, req.num_computed_tokens)
            else:
                if req.num_computed_tokens == 0:
                    if self.has_mamba_cache:
                        # A hybrid request may only reuse a KV prefix up to a
                        # block boundary whose recurrent state snapshot exists:
                        # the snapshot restores the linear-attention rows so the
                        # resumed prefill starts from the cached boundary. The
                        # manager owns truncation here and restore after the
                        # state row is allocated; a None manager (unsupported
                        # model) drops the hit entirely.
                        cached_block_table, num_local_computed_tokens = (
                            self._truncate_mamba_prefill_hit(req)
                        )
                    else:
                        # Plain KV prefix reuse: no recurrent state to restore.
                        if self.enable_prefix_caching:
                            (
                                cached_block_table,
                                num_local_computed_tokens,
                            ) = self.cache_manager.get_computed_blocks(
                                req.block_hashes, req.get_prompt_length() - 1
                            )
                        else:
                            cached_block_table = []
                            num_local_computed_tokens = 0
                    if self.enable_prefix_caching:
                        self._stats.record_prefix_query(
                            req.get_prompt_length(), num_local_computed_tokens
                        )
                    if self.connector is not None and not self.has_mamba_cache:
                        ext_tokens, load_kv_async = (
                            self.connector.get_num_new_matched_tokens(
                                req, num_local_computed_tokens
                            )
                        )
                        num_external_computed_tokens = ext_tokens
                    else:
                        # Recurrent state never crosses the KV connector (it has
                        # no channel for it), so a mamba request must prefill
                        # locally even under PD disaggregation.
                        load_kv_async = False
                        num_external_computed_tokens = 0

                    available_cached_tokens = (
                        num_local_computed_tokens + num_external_computed_tokens
                    )
                    num_computed_tokens = min(
                        available_cached_tokens,
                        max(req.get_prompt_length() - 1, 0),
                    )
                    num_new_tokens = req.get_prompt_length() - num_computed_tokens

                    # Chunked prefill: cap this step's tokens at the
                    # chunk size (block aligned). The rest of the prompt
                    # is scheduled in later steps; blocks allocated here
                    # stay referenced by the request, so a resumed chunk
                    # attends to the KV of earlier chunks.
                    num_scheduled_tokens = None
                    if not load_kv_async and not req.has_multimodal_inputs:
                        size = self._prefill_step_size(
                            num_new_tokens, current_num_batched_tokens
                        )
                        if size < num_new_tokens:
                            num_scheduled_tokens = size
                    # Early token budget check: skip can_accept_request and allocate_slots
                    # for requests that would exceed the per-schedule token budget.
                    if not load_kv_async:
                        num_tokens_this_step = (
                            num_scheduled_tokens
                            if num_scheduled_tokens is not None
                            else req.get_prompt_length() - num_computed_tokens
                        )
                        if self._exceeds_token_budget(
                            current_num_batched_tokens,
                            num_tokens_this_step,
                            len(scheduled_requests),
                        ):
                            if num_local_computed_tokens > 0:
                                self.cache_manager.free_blocks(cached_block_table)
                            if (
                                num_decode_requests
                                and self.chunked_prefill_size is None
                            ):
                                self._whole_prefill_retry = req
                            else:
                                deferred_requests.append(req)
                            break

                    if not self.can_accept_request(
                        req,
                        num_local_computed_tokens,
                        current_prefill_extra_blocks,
                    ):
                        logger.debug(
                            "Insufficient KV cache blocks for request %s, deferring.",
                            req.request_id,
                        )

                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        # Keep scanning: a queued chunked resume behind
                        # this request may still fit, and blocking the
                        # head would deadlock chunked requests that
                        # already hold blocks.
                        continue

                    allocation = self.cache_manager.allocate_slots(
                        num_scheduled_tokens
                        if num_scheduled_tokens is not None
                        else num_new_tokens,
                        num_computed_tokens=num_computed_tokens,
                        cached_block_table=cached_block_table,
                    )

                    if allocation is None:
                        logger.warning(
                            "Failed to allocate KV cache blocks for request: %s",
                            req.request_id,
                        )
                        if num_local_computed_tokens > 0:
                            self.cache_manager.free_blocks(cached_block_table)
                        deferred_requests.append(req)
                        break
                    req_blocks, slot_mapping = allocation

                    if self.has_mamba_cache and req.mamba_cache_index is None:
                        req.mamba_cache_index = self.mamba_cache_manager.allocate()
                        if req.mamba_cache_index is None:
                            self.cache_manager.free_blocks(req_blocks)
                            logger.warning(
                                "Insufficient mamba cache rows for request %s, deferring.",
                                req.request_id,
                            )
                            deferred_requests.append(req)
                            break
                        # Cache hit: restore the prefix snapshot into the fresh
                        # row so the resumed prefill starts from the cached
                        # recurrent state, before any forward reads the row.
                        self._restore_mamba_hit(req, num_local_computed_tokens)

                    req.block_table = req_blocks
                    req.slot_mapping = slot_mapping
                    req.num_blocks = len(req_blocks)
                    req.num_local_cached_tokens = (
                        num_local_computed_tokens
                        if load_kv_async
                        else num_computed_tokens
                    )
                    req.num_cache_indexed_blocks = len(cached_block_table)
                    req.num_computed_tokens = num_computed_tokens
                    req.num_scheduled_tokens = num_scheduled_tokens
                    req.chunked_prefill_pending = num_scheduled_tokens is not None and (
                        num_computed_tokens + num_scheduled_tokens
                        < req.get_prompt_length()
                    )

                    if self.connector is not None:
                        self.connector.update_state_after_alloc(
                            req,
                            req.block_table,
                            num_external_computed_tokens,
                            self.block_size,
                        )
                elif req.chunked_prefill_pending:
                    # Resume a chunked prefill: extend the request's
                    # block table for the next chunk. Blocks held from
                    # earlier chunks keep their KV, so later chunks
                    # attend to the full prefix. The mamba recurrent
                    # state row written by the previous chunk is picked
                    # up by the processor via num_local_cached_tokens.
                    load_kv_async = False
                    computed_start = req.num_computed_tokens
                    remaining = req.get_prompt_length() - computed_start
                    num_scheduled = self._prefill_step_size(
                        remaining, current_num_batched_tokens
                    )
                    if self._exceeds_token_budget(
                        current_num_batched_tokens,
                        num_scheduled,
                        len(scheduled_requests),
                    ):
                        deferred_requests.append(req)
                        break
                    allocation = self.cache_manager.allocate_slots(
                        num_scheduled,
                        num_computed_tokens=computed_start,
                        cached_block_table=req.block_table,
                    )
                    if allocation is None:
                        logger.warning(
                            "Failed to allocate KV cache blocks for "
                            "chunked request %s, deferring.",
                            req.request_id,
                        )
                        deferred_requests.append(req)
                        # Same head-of-line reasoning as the
                        # can_accept_request defer: a resume that
                        # cannot grow must not block chunked
                        # resumes behind it that can.
                        continue
                    req.block_table, req.slot_mapping = allocation
                    req.num_blocks = len(req.block_table)
                    req.num_local_cached_tokens = computed_start
                    req.num_scheduled_tokens = num_scheduled
                    req.chunked_prefill_pending = (
                        computed_start + num_scheduled < req.get_prompt_length()
                    )
                else:
                    load_kv_async = False
                    num_tokens_this_step = (
                        req.get_prompt_length() - req.num_local_cached_tokens
                    )
                    if self._exceeds_token_budget(
                        current_num_batched_tokens,
                        num_tokens_this_step,
                        len(scheduled_requests),
                    ):
                        deferred_requests.append(req)
                        break
                    self.commit_computed_tokens(req, req.num_computed_tokens)

            if load_kv_async:
                req.status = RequestStatus.WAITING_FOR_REMOTE_KVS
                self.remote_kv_requests[req.request_id] = req
                self.pending_kv_decode_blocks += (
                    req.sampling_params.max_tokens + self.block_size - 1
                ) // self.block_size
                continue
            if _v4_profile in ("channel_int8", "packed_int4"):
                current_prefill_extra_blocks += self._get_remaining_kv_blocks(req)
            else:
                current_prefill_extra_blocks += self._get_prefill_extra_blocks(req)
            scheduled_requests.append(req)
            if _v4_profile == "dynamic_offset":
                if req.chunked_prefill_pending:
                    num_tokens_this_step = req.num_scheduled_tokens
                else:
                    num_tokens_this_step = (
                        req.get_prefill_length() - req.num_local_cached_tokens
                    )
            else:
                if req.chunked_prefill_pending:
                    num_tokens_this_step = req.num_scheduled_tokens
                else:
                    num_tokens_this_step = (
                        req.get_prompt_length() - req.num_local_cached_tokens
                    )
            current_num_batched_tokens += num_tokens_this_step

            req.status = RequestStatus.RUNNING
            if _v4_profile == "dynamic_offset":
                if self.single_prefill_step or (
                    self.dynamic_single_prefill_min_tokens > 0
                    and req.get_prefill_length()
                    >= self.dynamic_single_prefill_min_tokens
                ):
                    break
        if _v4_profile == "dynamic_offset":
            pass
        else:
            if deferred_requests:
                for req in deferred_requests:
                    self.waiting_queue.sync_q.put(req)

        for prefilled_request in scheduled_requests:
            if prefilled_request.request_id not in self._decode_priority:
                self._decode_priority[prefilled_request.request_id] = (
                    self._decode_admission_sequence
                )
                self._decode_admission_sequence += 1

        is_prefill = len(scheduled_requests) > num_decode_requests
        if is_prefill:
            if _v4_profile in ("channel_int8", "packed_int4"):
                self._mtp_prefills = (
                    self._mtp_prefills + 1 if self._last_batch_was_prefill else 1
                )
            for scheduled in scheduled_requests:
                if scheduled.num_scheduled_tokens is not None:
                    self._stats.record_prefill(scheduled.num_scheduled_tokens)
                else:
                    self._stats.record_prefill(
                        scheduled.get_prompt_length()
                        - scheduled.num_local_cached_tokens
                    )
        # Decode rows are counted inside _schedule_running (the single point
        # where they enter a batch, whether via mixed batching at the top of
        # schedule() or via the fallback pass below), so every generated
        # token is counted exactly once.
        if not scheduled_requests and (not self.enable_mixed_batching or retry_whole):
            self._schedule_running(
                scheduled_requests, seen_request_objects, self.max_batch_size
            )
        if _v4_profile == "dynamic_offset":
            if self._incremental_deepseek_v4_kv and not scheduled_requests:
                # With no decode rows to preempt, partial prefills can pin every
                # page while each waits for its next chunk. Give the oldest one
                # room to finish before retrying the lowest-priority prefix.
                blocked = [
                    req for req in deferred_requests if req.chunked_prefill_pending
                ]
                if len(blocked) >= 2:
                    victim = max(
                        reversed(blocked),
                        key=lambda req: self._decode_priority.get(
                            req.request_id, float("inf")
                        ),
                    )
                    self._reset_v4_cache(victim)
                    deferred_requests.remove(victim)
                    deferred_requests.append(victim)

            for req in deferred_requests:
                self.waiting_queue.sync_q.put(req)

        # Promote completed remote KV transfers (lower priority than running queue).
        # Cleanup (is_finished, failed re-queue) runs unconditionally; batch append only if slots remain.
        if not is_prefill and self.connector is not None and self.remote_kv_requests:
            for req_id in list(self.remote_kv_requests.keys()):
                req = self.remote_kv_requests[req_id]
                if req.is_finished():
                    self.complete_requests([req])
                    continue
                if req_id in self.failed_receiving_kv_req_ids:
                    logger.warning(
                        f"Request {req_id[:8]}... failed receiving KV, re-queuing for prefill."
                    )
                    self.update_waiting_for_remote_kv(req)
                    req.status = RequestStatus.WAITING
                    self.waiting_queue.sync_q.put(req)
                elif req_id in self.finished_receiving_kv_req_ids:
                    if len(scheduled_requests) < self.max_batch_size:
                        logger.info(
                            f"Request {req_id[:8]}... finished receiving KV, scheduling for decode."
                        )
                        self.update_waiting_for_remote_kv(req)
                        req.status = RequestStatus.RUNNING
                        scheduled_requests.append(req)
                    else:
                        break  # Defer promotion to next schedule() if batch is full

        if scheduled_requests:
            self._last_batch_was_prefill = is_prefill
            if self._nsa_owner_clock is not None:
                self.cache_manager.validate_nsa_request_writes(
                    scheduled_requests, decode=not is_prefill
                )
            scheduler_output = SchedulerOutput(
                scheduled_requests=scheduled_requests,
                is_prefill=is_prefill,
                num_decode_requests=num_decode_requests if is_prefill else None,
                speculative_cache_ops=self.speculative_cache_ops,
                nsa_owner=(
                    capture_owner_batch(
                        self.cache_manager, scheduled_requests, is_prefill
                    )
                    if self._nsa_owner_clock is not None
                    else None
                ),
            )

            if self.connector is not None:
                meta = self.connector.build_connector_meta()
                scheduler_output.kv_connector_metadata = meta
            self._maybe_log_stats()
            return self._publish_nsa_handoff(scheduler_output)
        if _v4_profile in ("channel_int8", "packed_int4"):
            if skip_waiting:
                # Canceled decodes and failed transfers must not leave runnable
                # waiting work idle. Reset first so this retry is bounded.
                self._last_batch_was_prefill = False
                return self.schedule()

        if self.connector is not None:
            scheduler_output = SchedulerOutput(
                scheduled_requests=[],
                speculative_cache_ops=self.speculative_cache_ops,
            )
            meta = self.connector.build_connector_meta()
            scheduler_output.kv_connector_metadata = meta
            self._maybe_log_stats()
            return scheduler_output

        self._last_batch_was_prefill = False
        self._maybe_log_stats()
        return None

    def _prefill_step_size(self, remaining: int, used: int) -> int:
        if self.chunked_prefill_size is None:
            return remaining
        size = min(remaining, self.chunked_prefill_size)
        budget = self.max_num_batched_tokens - used
        if _v4_profile == "dynamic_offset":
            if (
                self.enable_mixed_batching or self._pack_deepseek_v4_prefill
            ) and size > budget:
                # Align an intermediate slice. A final slice may be shorter.
                aligned = budget // self.block_size * self.block_size
                if aligned > 0:
                    return aligned
        else:
            if self.enable_mixed_batching and size > budget:
                # Only full pages can be resumed. A final slice can be shorter.
                aligned = budget // self.block_size * self.block_size
                if aligned > 0:
                    return aligned
        return size

    if _v4_profile in ("channel_int8", "packed_int4"):

        def _schedule_running(self, scheduled_requests, seen_request_objects, limit):
            # Process Running queue (decode phase)
            if _v4_profile == "packed_int4" and isinstance(self.running_queue, PriorityRequestQueue):
                self.running_queue.reorder_for_decode(self._decode_priority)
            else:
                running_requests = []
                while True:
                    try:
                        running_requests.append(self.running_queue.sync_q.get_nowait())
                    except queue.Empty:
                        break
                running_requests.sort(
                    key=lambda req: self._decode_priority.get(req.request_id, float("inf"))
                )
                for running_request in running_requests:
                    self.running_queue.sync_q.put_nowait(running_request)

            running_to_inspect = self.running_queue.sync_q.qsize()
            while running_to_inspect > 0 and len(scheduled_requests) < limit:
                running_to_inspect -= 1
                try:
                    req = self.running_queue.sync_q.get_nowait()
                    self._dequeued_request = req
                except queue.Empty:
                    break
                if id(req) in seen_request_objects:
                    self._completion_failed = True
                    raise RuntimeError("paged request appeared twice in one schedule")
                seen_request_objects.add(id(req))
                self._claim_request(req)
                self._dequeued_request = None
                if (
                    self._on_aborted_request
                    and req.is_aborted()
                    and not req.is_finished()
                ):
                    self._on_aborted_request(req)
                # Skip requests that were already finished (e.g., timed out/canceled while running)
                if req.is_finished():
                    self.complete_requests([req])
                    continue

                # Decode phase: allocate slot for newly generated token
                req.block_table, new_slot = self.cache_manager.append_slot(
                    req.block_table, req.get_total_length()
                )
                req.slot_mapping = [new_slot]
                req.num_blocks = len(req.block_table)
                req.num_local_cached_tokens = req.get_total_length() - 1
                scheduled_requests.append(req)
                self._stats.record_decode()
    elif _v4_profile == "dynamic_offset":

        def _schedule_running(self, scheduled_requests, seen_request_objects, limit):
            if self._incremental_deepseek_v4_kv:
                self._schedule_v4_incremental_decode(
                    scheduled_requests, seen_request_objects, limit
                )
                return
            # Process Running queue (decode phase)
            running_requests = []
            while True:
                try:
                    running_requests.append(self.running_queue.sync_q.get_nowait())
                except queue.Empty:
                    break
            running_requests.sort(
                key=lambda req: self._decode_priority.get(req.request_id, float("inf"))
            )
            for running_request in running_requests:
                self.running_queue.sync_q.put_nowait(running_request)

            running_to_inspect = self.running_queue.sync_q.qsize()
            while running_to_inspect > 0 and len(scheduled_requests) < limit:
                running_to_inspect -= 1
                try:
                    req = self.running_queue.sync_q.get_nowait()
                    self._dequeued_request = req
                except queue.Empty:
                    break
                if id(req) in seen_request_objects:
                    self._completion_failed = True
                    raise RuntimeError("paged request appeared twice in one schedule")
                seen_request_objects.add(id(req))
                self._claim_request(req)
                self._dequeued_request = None
                # Skip requests that were already finished (e.g., timed out/canceled while running)
                if req.is_finished():
                    self.complete_requests([req])
                    continue

                # Decode phase: allocate slot for newly generated token
                if self.enable_deepseek_v4_cache:
                    req.block_table, new_slot = self._append_deepseek_v4_slots(req)
                else:
                    req.block_table, new_slot = self.cache_manager.append_slot(
                        req.block_table, req.get_total_length()
                    )
                req.slot_mapping = [new_slot]
                req.num_blocks = len(req.block_table)
                req.num_local_cached_tokens = req.get_total_length() - 1
                scheduled_requests.append(req)
                self._stats.record_decode()

        def _schedule_v4_incremental_decode(self, scheduled, seen, limit):
            requests = [
                self.running_queue.sync_q.get_nowait()
                for _ in range(self.running_queue.sync_q.qsize())
            ]
            requests.sort(key=lambda req: self._decode_priority[req.request_id])
            remaining = deque(requests)
            groups = self._deepseek_v4_cache_groups()
            lookahead = [0] * len(groups)
            try:
                while remaining and len(scheduled) < limit:
                    request = remaining.popleft()
                    self._dequeued_request = request
                    if id(request) in seen:
                        raise RuntimeError(
                            "paged request appeared twice in one schedule"
                        )
                    seen.add(id(request))
                    self._claim_request(request)
                    if request.is_finished():
                        self.complete_requests([request])
                        self._dequeued_request = None
                        continue

                    length = request.get_total_length()
                    # A normal decode wholly inside every allocated page needs
                    # no new block, eviction, or lookahead reservation. Commit
                    # already recycled sliding pages up to the previous token.
                    position = length - 1
                    if (
                        not self._decode_lookahead_tokens
                        and position > 0
                        and all(
                            position % manager.block_size
                            and len(table := getattr(request, field))
                            == position // manager.block_size + 1
                            and table[-1] > 0
                            for manager, field in groups
                        )
                    ):
                        request.slot_mapping = [
                            request.block_table[-1] * self.block_size
                            + position % self.block_size
                        ]
                        request.num_blocks = len(request.block_table)
                        request.num_local_cached_tokens = position
                        scheduled.append(request)
                        self._dequeued_request = None
                        continue
                    needed = [
                        max(
                            0,
                            (
                                length
                                + self._decode_lookahead_tokens
                                + manager.block_size
                                - 1
                            )
                            // manager.block_size
                            - len(getattr(request, field_name)),
                        )
                        for manager, field_name in groups
                    ]
                    while True:
                        enough = all(
                            extra + booking <= manager.get_num_free_blocks()
                            or extra + booking <= manager.get_total_usable_blocks()
                            for extra, booking, (manager, _) in zip(
                                needed, lookahead, groups
                            )
                        )
                        if enough:
                            break
                        victim = remaining.pop() if remaining else request
                        self._claim_request(victim)
                        if victim.is_finished():
                            self.complete_requests([victim])
                        else:
                            self._preempt_v4_request(victim)
                        if victim is request:
                            break

                    if enough:
                        request.block_table, slot = self._append_deepseek_v4_slots(
                            request
                        )
                        request.slot_mapping = [slot]
                        request.num_blocks = len(request.block_table)
                        request.num_local_cached_tokens = length - 1
                        scheduled.append(request)
                        for index, (manager, _) in enumerate(groups):
                            lookahead[index] += (
                                length + self._decode_lookahead_tokens - 1
                            ) // manager.block_size - (length - 1) // manager.block_size
                    self._dequeued_request = None
            finally:
                for request in remaining:
                    self.running_queue.sync_q.put_nowait(request)

        def _reset_v4_cache(self, request):
            # A partial prefill keeps its original replay boundary (or None for
            # a new prompt). Only preempting a decode establishes a new boundary.
            self._free_deepseek_v4_tables(request)
            request.num_computed_tokens = 0
            request.num_local_cached_tokens = 0
            request.num_cache_indexed_blocks = 0
            request.num_scheduled_tokens = None
            request.num_blocks = 0
            request.slot_mapping = []
            request.chunked_prefill_pending = False
            request.status = RequestStatus.WAITING

        def _preempt_v4_request(self, request):
            self._reset_v4_cache(request)
            request.kv_recompute_until = request.get_total_length() - 1
            self._preempted_v4.appendleft(request)
            logger.debug(
                "Preempted DeepSeek V4 request %s for KV capacity", request.request_id
            )
    else:

        def _schedule_running(self, scheduled_requests, seen_request_objects, limit):
            # Process Running queue (decode phase)
            running_requests = []
            while True:
                try:
                    running_requests.append(self.running_queue.sync_q.get_nowait())
                except queue.Empty:
                    break
            running_requests.sort(
                key=lambda req: self._decode_priority.get(req.request_id, float("inf"))
            )
            for running_request in running_requests:
                self.running_queue.sync_q.put_nowait(running_request)

            running_to_inspect = self.running_queue.sync_q.qsize()
            while running_to_inspect > 0 and len(scheduled_requests) < limit:
                running_to_inspect -= 1
                try:
                    req = self.running_queue.sync_q.get_nowait()
                    self._dequeued_request = req
                except queue.Empty:
                    break
                if id(req) in seen_request_objects:
                    self._completion_failed = True
                    raise RuntimeError("paged request appeared twice in one schedule")
                seen_request_objects.add(id(req))
                self._claim_request(req)
                self._dequeued_request = None
                # Skip requests that were already finished (e.g., timed out/canceled while running)
                if req.is_finished():
                    self.complete_requests([req])
                    continue

                # Decode phase: allocate slot for newly generated token
                req.block_table, new_slot = self.cache_manager.append_slot(
                    req.block_table, req.get_total_length()
                )
                req.slot_mapping = [new_slot]
                req.num_blocks = len(req.block_table)
                req.num_local_cached_tokens = req.get_total_length() - 1
                scheduled_requests.append(req)
                self._stats.record_decode()

    def update_waiting_for_remote_kv(self, request: InferenceRequest):
        self.remote_kv_requests.pop(request.request_id, None)
        self.pending_kv_decode_blocks -= (
            request.sampling_params.max_tokens + self.block_size - 1
        ) // self.block_size
        if request.request_id in self.failed_receiving_kv_req_ids:
            if request.num_computed_tokens:
                self.commit_computed_tokens(request, request.num_computed_tokens)
                request.slot_mapping = self.cache_manager.update_blocks_slot(
                    request.block_table,
                    request.num_computed_tokens,
                    request.get_prompt_length(),
                )
                request.num_local_cached_tokens = request.num_computed_tokens
            else:
                self.cache_manager.free_blocks(request.block_table)
                request.block_table = []
                request.slot_mapping = []
                request.num_local_cached_tokens = 0
            self.failed_receiving_kv_req_ids.discard(request.request_id)
        else:
            self.commit_computed_tokens(request, request.num_computed_tokens)
            request.num_local_cached_tokens = request.num_computed_tokens
        self.finished_receiving_kv_req_ids.discard(request.request_id)

    def _copy_mamba_rows(self, src_row: int, dst_row: int) -> None:
        """Copy one state pool row pair through the engine.

        Row copies fan out through the engine: each TP rank holds a shard
        of the state heads on its own device and copies the same row pair
        locally, so no device tensors cross into the scheduler. Row
        indexing (including the snapshot tail-row conversion) is the
        MambaSnapshotManager's contract; this callback only forwards
        copy_mamba_state(src, dst)."""
        self.mamba_state_copier(src_row, dst_row)

    def _on_mamba_snapshot_evicted(self, block_hash) -> int | None:
        """KV eviction hook: drop the snapshot for an evicted prefix."""
        return self.mamba_snapshot_pool.on_prefix_evicted(block_hash)

    def _truncate_mamba_prefill_hit(self, request: InferenceRequest):
        """Truncate a mamba request's KV prefix hit to the longest
        snapshotted boundary.

        Returns ``(block_table, num_local_computed_tokens)``; without a
        snapshot manager (unsupported model) the hit is dropped entirely -
        reusing KV with a zero state would silently corrupt generation."""
        if self.enable_prefix_caching and self.mamba_snapshot_pool is not None:
            return self.mamba_snapshot_pool.truncate_prefill_hit(
                request, self.cache_manager
            )
        return [], 0

    def _restore_mamba_hit(self, request, num_local_computed_tokens) -> None:
        """Restore the boundary snapshot into the request's state row.

        Must run in the step thread after the state row is allocated and
        before any forward reads it."""
        if self.mamba_snapshot_pool is not None:
            self.mamba_snapshot_pool.restore_hit(request, num_local_computed_tokens)

    def _maybe_snapshot_mamba_state(
        self, request: InferenceRequest, num_computed_tokens: int
    ) -> None:
        """Snapshot the request's recurrent state at a published block
        boundary, following SGLang's per-chunk checkpoint timing: the state
        row stays owned by the request until it finishes."""
        if self.mamba_snapshot_pool is None:
            return
        self.mamba_snapshot_pool.save_at_boundary(
            request, num_computed_tokens, request.block_hashes
        )

    def complete_requests(self, requests: List[InferenceRequest]):
        """Handle completed requests and free their blocks."""
        self._ensure_scheduler_thread()
        if len({id(req) for req in requests}) != len(requests):
            self._completion_failed = True
            raise RuntimeError("paged completion repeated an object in one batch")
        for req in requests:
            if req._paged_completion_state == "done":
                continue
            if (
                self._active_requests.get(req.request_id) is not req
                or req._paged_completion_state != "active"
            ):
                self._completion_failed = True
                raise RuntimeError("paged completion does not own this request object")
            if _v4_profile == "dynamic_offset":
                if req.status in [
                    RequestStatus.FINISHED,
                    RequestStatus.CANCELED,
                    RequestStatus.FAILED,
                    RequestStatus.TIMEOUT,
                ]:
                    req._paged_completion_state = "releasing"
                    try:
                        delay_free_blocks = False
                        if self.connector is not None:
                            delay_free_blocks, _ = self.connector.request_finished(
                                req, req.block_table, self.block_size
                            )

                        if req.request_id in self.remote_kv_requests:
                            self.pending_kv_decode_blocks -= (
                                req.sampling_params.max_tokens + self.block_size - 1
                            ) // self.block_size
                            self.remote_kv_requests.pop(req.request_id, None)
                            transfer_received = (
                                req.request_id in self.finished_receiving_kv_req_ids
                            )
                            self.finished_receiving_kv_req_ids.discard(req.request_id)
                            self.failed_receiving_kv_req_ids.discard(req.request_id)
                            if not transfer_received:
                                delay_free_blocks = True
                        if self.enable_deepseek_v4_cache and not delay_free_blocks:
                            self._free_deepseek_v4_tables(req)
                        elif req.block_table and not delay_free_blocks:
                            self.cache_manager.free_blocks(req.block_table)
                        elif req.block_table and delay_free_blocks:
                            self.pending_free_blocks[req.request_id] = list(
                                req.block_table
                            )
                        if self.mamba_cache_manager is not None:
                            self.mamba_cache_manager.free(req.mamba_cache_index)
                            req.mamba_cache_index = None
                    except BaseException:
                        req._paged_completion_state = "failed"
                        self._completion_failed = True
                        raise
                    req._paged_completion_state = "done"
                    del self._active_requests[req.request_id]
                    self._decode_priority.pop(req.request_id, None)

                    if req.status == RequestStatus.CANCELED:
                        logger.info(
                            f"Request {req.request_id[:8]}... canceled: {req.finish_reason}"
                        )
                    elif req.status == RequestStatus.FAILED:
                        logger.error(
                            f"Request {req.request_id[:8]}... failed: {req.finish_reason}"
                        )
                    elif req.status == RequestStatus.TIMEOUT:
                        logger.error(
                            f"Request {req.request_id[:8]}... timed out: {req.finish_reason}"
                        )
                else:
                    # A chunked prefill continues in the waiting
                    # queue; remaining prompt chunks are scheduled
                    # as prefill, not decode.
                    if req.chunked_prefill_pending:
                        req.status = RequestStatus.WAITING
                        self.waiting_queue.sync_q.put(req)
                    else:
                        # Keep device decode occupancy bounded. Extra prefilled
                        # requests retain their first token and KV pages while
                        # waiting for a running slot.
                        # Queue size alone misses requests whose output completion
                        # races with the next prefill batch. Admission priority is
                        # stable, so requests beyond the first decode batch pause
                        # even when the running queue is momentarily drained.
                        decode_priority = self._decode_priority.get(
                            req.request_id, None
                        )
                        if self.chunked_prefill_size is None and (
                            self.running_queue.sync_q.qsize() >= self.max_batch_size
                            or decode_priority is not None
                            and decode_priority >= self.max_batch_size
                        ):
                            self._paused_running_requests.append(req)
                        else:
                            self.running_queue.sync_q.put(req)
            else:
                if req.status in [
                    RequestStatus.FINISHED,
                    RequestStatus.CANCELED,
                    RequestStatus.FAILED,
                    RequestStatus.TIMEOUT,
                ]:
                    req._paged_completion_state = "releasing"
                    try:
                        delay_free_blocks = False
                        if self.connector is not None:
                            delay_free_blocks, _ = self.connector.request_finished(
                                req, req.block_table, self.block_size
                            )

                        if req.request_id in self.remote_kv_requests:
                            self.pending_kv_decode_blocks -= (
                                req.sampling_params.max_tokens + self.block_size - 1
                            ) // self.block_size
                            self.remote_kv_requests.pop(req.request_id, None)
                            transfer_received = (
                                req.request_id in self.finished_receiving_kv_req_ids
                            )
                            self.finished_receiving_kv_req_ids.discard(req.request_id)
                            self.failed_receiving_kv_req_ids.discard(req.request_id)
                            if not transfer_received:
                                delay_free_blocks = True
                        if req.block_table and not delay_free_blocks:
                            self.cache_manager.free_blocks(req.block_table)
                        elif req.block_table and delay_free_blocks:
                            self.pending_free_blocks[req.request_id] = list(
                                req.block_table
                            )
                        if self.mamba_cache_manager is not None:
                            self.mamba_cache_manager.free(req.mamba_cache_index)
                            req.mamba_cache_index = None
                    except BaseException:
                        req._paged_completion_state = "failed"
                        self._completion_failed = True
                        raise
                    req._paged_completion_state = "done"
                    del self._active_requests[req.request_id]
                    self._decode_priority.pop(req.request_id, None)

                    if req.status == RequestStatus.CANCELED:
                        logger.info(
                            f"Request {req.request_id[:8]}... canceled: {req.finish_reason}"
                        )
                    elif req.status == RequestStatus.FAILED:
                        logger.error(
                            f"Request {req.request_id[:8]}... failed: {req.finish_reason}"
                        )
                    elif req.status == RequestStatus.TIMEOUT:
                        logger.error(
                            f"Request {req.request_id[:8]}... timed out: {req.finish_reason}"
                        )
                else:
                    # A chunked prefill continues in the waiting
                    # queue; remaining prompt chunks are scheduled
                    # as prefill, not decode.
                    if req.chunked_prefill_pending:
                        req.status = RequestStatus.WAITING
                        self.waiting_queue.sync_q.put(req)
                    else:
                        # Keep device decode occupancy bounded. Extra prefilled
                        # requests retain their first token and KV pages while
                        # waiting for a running slot.
                        # Queue size alone misses requests whose output completion
                        # races with the next prefill batch. Admission priority is
                        # stable, so requests beyond the first decode batch pause
                        # even when the running queue is momentarily drained.
                        decode_priority = self._decode_priority.get(
                            req.request_id, None
                        )
                        if self.chunked_prefill_size is None and (
                            self.running_queue.sync_q.qsize() >= self.max_batch_size
                            or decode_priority is not None
                            and decode_priority >= self.max_batch_size
                        ):
                            self._paused_running_requests.append(req)
                        else:
                            self.running_queue.sync_q.put(req)

    def notify_failed_requests(self, finalize_request) -> None:
        """Notify after async fail-stop without retiring resource ownership."""
        for req in list(self._active_requests.values()) + list(
            self.remote_kv_requests.values()
        ):
            finalize_request(req)
        if self._dequeued_request is not None:
            finalize_request(self._dequeued_request)
        for work_queue in (self.waiting_queue.sync_q, self.running_queue.sync_q):
            while True:
                try:
                    req = work_queue.get_nowait()
                except queue.Empty:
                    break
                finalize_request(req)

    def shutdown_drain(self, finalize_request) -> None:
        """Retire all requests on the existing scheduler consumer thread.

        A connector transfer still holding pages has no proven quiescence
        barrier here. Notify waiters, but retain native/cache ownership and
        fail closed instead of freeing pages that a transfer may still read.
        """
        self._ensure_scheduler_thread()
        seen = set()
        for work_queue in (self.waiting_queue.sync_q, self.running_queue.sync_q):
            while True:
                try:
                    req = work_queue.get_nowait()
                    self._dequeued_request = req
                except queue.Empty:
                    break
                if id(req) in seen:
                    self._completion_failed = True
                    raise RuntimeError(
                        "paged shutdown found a duplicate queued request"
                    )
                seen.add(id(req))
                self._claim_request(req)
                self._dequeued_request = None

        self._whole_prefill_retry = None
        if _v4_profile == "dynamic_offset":
            self._preempted_v4.clear()
        active = list(self._active_requests.values())
        for req in active:
            finalize_request(req)

        if (
            self.remote_kv_requests
            or self.pending_free_blocks
            or self.pending_kv_decode_blocks
        ):
            self._completion_failed = True
            raise RuntimeError(
                "paged connector transfer pending during shutdown; "
                "native cache ownership retained"
            )

        self.complete_requests(active)
        if self._active_requests or self.pending_free_blocks:
            self._completion_failed = True
            raise RuntimeError("paged shutdown left cache ownership active")

    if _v4_profile in ("channel_int8", "packed_int4"):

        def _get_running_decode_blocks(self) -> int:
            """Read running reservations without changing their queue order."""
            total_required_blocks = 0

            # Calculate blocks needed for running requests
            for req in self.running_queue.snapshot():
                # Existing KV pages can still hold future decode tokens.
                total_required_blocks += self._get_remaining_kv_blocks(req)

            return total_required_blocks

        def can_accept_request(
            self,
            request: InferenceRequest,
            num_local_computed_tokens: int,
            current_prefill_extra_blocks: int = 0,
            *,
            running_decode_blocks: Optional[int] = None,
        ) -> bool:
            if (
                self.mamba_cache_manager is not None
                and request.mamba_cache_index is None
                and not self.mamba_cache_manager.can_allocate()
            ):
                return False

            total_required_blocks = (
                self._get_running_decode_blocks()
                if running_decode_blocks is None
                else running_decode_blocks
            )

            # Reserve capacity for incomplete chunked requests in the
            # waiting queue: they already hold blocks for earlier chunks
            # and will need more to finish their prompt and decode. Without
            # this, several chunked requests can each pass admission and
            # together hold every free block, deadlocking the scheduler.
            for other in self.waiting_queue.snapshot():
                if other is request or not other.chunked_prefill_pending:
                    continue
                total_for_completion = (
                    other.get_prompt_length()
                    + other.sampling_params.max_tokens
                    + self.block_size
                    - 1
                ) // self.block_size
                total_required_blocks += max(
                    total_for_completion - len(other.block_table),
                    0,
                )

            if self.chunked_prefill_size is None:
                for paused_request in self._paused_running_requests:
                    paused_sequence_length = (
                        paused_request.get_prompt_length()
                        + paused_request.sampling_params.max_tokens
                    )
                    total_required_blocks += (
                        paused_sequence_length + self.block_size - 1
                    ) // self.block_size

            # Calculate blocks needed for the new request
            if request.speculative_page_budget:
                total_required_blocks += request.speculative_page_budget
            else:
                total_length = request.get_prompt_length() - num_local_computed_tokens
                total_length += request.sampling_params.max_tokens
                total_required_blocks += (
                    total_length + self.block_size - 1
                ) // self.block_size

            # Include decode headroom for WAITING_FOR_REMOTE_KVS requests, which
            # hold prompt blocks but will also need decode blocks once promoted.
            total_required_blocks += self.pending_kv_decode_blocks

            # Include decode headroom for requests accepted earlier in this batch.
            total_required_blocks += current_prefill_extra_blocks

            if self.chunked_prefill_size is not None:
                return (
                    total_required_blocks
                    <= self.cache_manager.get_total_usable_blocks()
                )

            admission_limit = (
                self.cache_manager.num_blocks - self._kv_admission_reserve_blocks
            )
            return total_required_blocks <= admission_limit

        def _get_remaining_kv_blocks(self, request: InferenceRequest) -> int:
            if request.speculative_page_budget:
                return max(
                    request.speculative_page_budget - len(request.block_table), 0
                )
            total_length = request.get_prompt_length()
            total_length += request.sampling_params.max_tokens
            total_required_blocks = (
                total_length + self.block_size - 1
            ) // self.block_size
            return max(total_required_blocks - len(request.block_table), 0)
    elif _v4_profile == "dynamic_offset":

        def _allocate_deepseek_v4_slots(
            self,
            request: InferenceRequest,
            num_new_tokens: int,
            num_computed_tokens: int,
            decode_lookahead: tuple[int, ...] = (),
        ):
            allocations = []
            for index, (manager, field_name) in enumerate(
                self._deepseek_v4_cache_groups()
            ):
                allocation_options = (
                    {"allow_partial_last_block": True}
                    if field_name in ("ratio4_block_table", "ratio128_block_table")
                    else {}
                )
                allocation = manager.allocate_slots(
                    num_new_tokens,
                    num_computed_tokens=num_computed_tokens,
                    cached_block_table=getattr(request, field_name),
                    **allocation_options,
                )
                if allocation is not None:
                    allocations.append((manager, field_name, allocation))
                    reserve = decode_lookahead[index] if decode_lookahead else 0
                    if not reserve or manager.get_total_usable_blocks() >= reserve:
                        continue
                for previous_manager, previous_field, (table, _) in allocations:
                    original_size = len(getattr(request, previous_field))
                    previous_manager.release_provisional_blocks(table[original_size:])
                return None

            main_table, slot_mapping = allocations[0][2]
            for _, field_name, (table, _) in allocations:
                setattr(request, field_name, table)
            return main_table, slot_mapping

        def _append_deepseek_v4_slots(self, request: InferenceRequest):
            new_slot = None
            for manager, field_name in self._deepseek_v4_cache_groups():
                table, slot = manager.append_slot(
                    getattr(request, field_name), request.get_total_length()
                )
                setattr(request, field_name, table)
                if new_slot is None:
                    new_slot = slot
            return request.block_table, new_slot

        def _free_deepseek_v4_tables(self, request: InferenceRequest) -> None:
            for manager, field_name in self._deepseek_v4_cache_groups():
                manager.free_blocks(getattr(request, field_name))
                setattr(request, field_name, [])

        def _deepseek_v4_cache_groups(self):
            return [
                (self.cache_manager, "block_table"),
                (self.ratio4_cache_manager, "ratio4_block_table"),
                (self.ratio128_cache_manager, "ratio128_block_table"),
                (self.state4_cache_manager, "state4_block_table"),
                (self.state128_cache_manager, "state128_block_table"),
            ]

        def _deepseek_v4_reserved_blocks(self, manager, field_name, request):
            """Return future blocks needed by a full-sequence DSV4 cache table."""
            max_tokens = request.sampling_params.max_tokens
            if max_tokens is None:
                # Unbounded generation has no budget; only let it consume a pool
                # that is otherwise idle.
                return manager.get_total_usable_blocks()
            total_tokens = request.get_prompt_length() + int(max_tokens)
            required_blocks = (
                total_tokens + manager.block_size - 1
            ) // manager.block_size
            return max(required_blocks - len(getattr(request, field_name)), 0)

        def _deepseek_v4_has_reserved_capacity(self, request):
            """Check full prompt/output capacity for non-sliding DSV4 tables."""
            for manager, field_name in (
                (self.ratio4_cache_manager, "ratio4_block_table"),
                (self.ratio128_cache_manager, "ratio128_block_table"),
            ):
                required = self._deepseek_v4_reserved_blocks(
                    manager, field_name, request
                )
                for live_request in self._active_requests.values():
                    if (
                        live_request is request
                        or live_request.is_finished()
                        or not getattr(live_request, field_name)
                    ):
                        continue
                    required += self._deepseek_v4_reserved_blocks(
                        manager, field_name, live_request
                    )
                if required > manager.get_total_usable_blocks():
                    return False
            return True

        def can_accept_request(
            self,
            request: InferenceRequest,
            num_local_computed_tokens: int,
            current_prefill_extra_blocks: int = 0,
        ) -> bool:
            if (
                self.mamba_cache_manager is not None
                and request.mamba_cache_index is None
                and not self.mamba_cache_manager.can_allocate()
            ):
                return False

            if self.enable_deepseek_v4_cache:
                if self._compact_v4_state:
                    # Chunked requests retain a live window even in the waiting
                    # queue. Bound all such owners, including pending replays.
                    owners = sum(
                        1
                        for live in self._active_requests.values()
                        if live is not request
                        and live.block_table
                        and not live.is_finished()
                    )
                    if owners >= self.max_batch_size:
                        return False
                if self._incremental_deepseek_v4_kv:
                    for manager, field_name in (
                        (self.ratio4_cache_manager, "ratio4_block_table"),
                        (self.ratio128_cache_manager, "ratio128_block_table"),
                    ):
                        need = 0
                        for live in self._active_requests.values():
                            table = getattr(live, field_name)
                            if live is not request and (
                                live.is_finished() or not table
                            ):
                                continue
                            length = live.get_prefill_length()
                            # Leave the outstanding token and one draft position for
                            # running requests and for this request after replay.
                            if live.kv_recompute_until is not None or (
                                live is not request and not live.chunked_prefill_pending
                            ):
                                length = (
                                    live.get_total_length()
                                    + self._decode_lookahead_tokens
                                )
                            pages = (
                                length + manager.block_size - 1
                            ) // manager.block_size
                            need += max(0, pages - len(table))
                        if need > manager.get_total_usable_blocks():
                            return False
                elif not self._deepseek_v4_has_reserved_capacity(request):
                    return False
                prompt_tokens = request.get_prefill_length()
                if (
                    self._incremental_deepseek_v4_kv
                    and self.chunked_prefill_size is not None
                ):
                    prompt_tokens = min(prompt_tokens, self.chunked_prefill_size)
                requirements = (
                    (prompt_tokens + 31) // 32,
                    (prompt_tokens + 127) // 128,
                    (prompt_tokens + 4095) // 4096,
                    (prompt_tokens + self.state4_cache_manager.block_size - 1)
                    // self.state4_cache_manager.block_size,
                    (prompt_tokens + self.state128_cache_manager.block_size - 1)
                    // self.state128_cache_manager.block_size,
                )
                managers = (
                    self.cache_manager,
                    self.ratio4_cache_manager,
                    self.ratio128_cache_manager,
                    self.state4_cache_manager,
                    self.state128_cache_manager,
                )
                return all(
                    manager.get_total_usable_blocks() >= required
                    for manager, required in zip(managers, requirements)
                )

            total_required_blocks = 0

            # Calculate blocks needed for running requests
            running_queue_size = self.running_queue.sync_q.qsize()
            for _ in range(running_queue_size):
                req = self.running_queue.sync_q.get()
                if self.chunked_prefill_size is not None:
                    remaining_tokens = (
                        req.sampling_params.max_tokens - req.get_num_generated_tokens()
                    )
                    num_blocks_needed = (
                        remaining_tokens + self.block_size - 1
                    ) // self.block_size
                else:
                    total_sequence_length = (
                        req.get_prompt_length() + req.sampling_params.max_tokens
                    )
                    num_blocks_needed = (
                        total_sequence_length + self.block_size - 1
                    ) // self.block_size
                total_required_blocks += num_blocks_needed
                self.running_queue.sync_q.put(req)

            # Reserve capacity for incomplete chunked requests in the
            # waiting queue: they already hold blocks for earlier chunks
            # and will need more to finish their prompt and decode. Without
            # this, several chunked requests can each pass admission and
            # together hold every free block, deadlocking the scheduler.
            waiting_queue_size = self.waiting_queue.sync_q.qsize()
            for _ in range(waiting_queue_size):
                other = self.waiting_queue.sync_q.get()
                self.waiting_queue.sync_q.put(other)
                if other is request or not other.chunked_prefill_pending:
                    continue
                total_for_completion = (
                    other.get_prompt_length()
                    + other.sampling_params.max_tokens
                    + self.block_size
                    - 1
                ) // self.block_size
                total_required_blocks += max(
                    total_for_completion - len(other.block_table),
                    0,
                )

            if self.chunked_prefill_size is None:
                for paused_request in self._paused_running_requests:
                    paused_sequence_length = (
                        paused_request.get_prompt_length()
                        + paused_request.sampling_params.max_tokens
                    )
                    total_required_blocks += (
                        paused_sequence_length + self.block_size - 1
                    ) // self.block_size

            # Calculate blocks needed for the new request
            total_length = request.get_prompt_length() - num_local_computed_tokens
            total_length += request.sampling_params.max_tokens
            num_blocks_needed = (total_length + self.block_size - 1) // self.block_size
            total_required_blocks += num_blocks_needed

            # Include decode headroom for WAITING_FOR_REMOTE_KVS requests, which
            # hold prompt blocks but will also need decode blocks once promoted.
            total_required_blocks += self.pending_kv_decode_blocks

            # Include decode headroom for requests accepted earlier in this batch.
            total_required_blocks += current_prefill_extra_blocks

            if self.chunked_prefill_size is not None:
                return (
                    total_required_blocks
                    <= self.cache_manager.get_total_usable_blocks()
                )

            admission_limit = (
                self.cache_manager.num_blocks - self._kv_admission_reserve_blocks
            )
            return total_required_blocks <= admission_limit

        def _get_prefill_extra_blocks(self, request: InferenceRequest) -> int:
            total_length = request.get_prompt_length()
            total_length += request.sampling_params.max_tokens
            total_required_blocks = (
                total_length + self.block_size - 1
            ) // self.block_size
            return max(total_required_blocks - len(request.block_table), 0)
    else:

        def can_accept_request(
            self,
            request: InferenceRequest,
            num_local_computed_tokens: int,
            current_prefill_extra_blocks: int = 0,
        ) -> bool:
            if (
                self.mamba_cache_manager is not None
                and request.mamba_cache_index is None
                and not self.mamba_cache_manager.can_allocate()
            ):
                return False

            total_required_blocks = 0

            # Calculate blocks needed for running requests
            running_queue_size = self.running_queue.sync_q.qsize()
            for _ in range(running_queue_size):
                req = self.running_queue.sync_q.get()
                if self.chunked_prefill_size is not None:
                    remaining_tokens = (
                        req.sampling_params.max_tokens - req.get_num_generated_tokens()
                    )
                    num_blocks_needed = (
                        remaining_tokens + self.block_size - 1
                    ) // self.block_size
                else:
                    total_sequence_length = (
                        req.get_prompt_length() + req.sampling_params.max_tokens
                    )
                    num_blocks_needed = (
                        total_sequence_length + self.block_size - 1
                    ) // self.block_size
                total_required_blocks += num_blocks_needed
                self.running_queue.sync_q.put(req)

            # Reserve capacity for incomplete chunked requests in the
            # waiting queue: they already hold blocks for earlier chunks
            # and will need more to finish their prompt and decode. Without
            # this, several chunked requests can each pass admission and
            # together hold every free block, deadlocking the scheduler.
            waiting_queue_size = self.waiting_queue.sync_q.qsize()
            for _ in range(waiting_queue_size):
                other = self.waiting_queue.sync_q.get()
                self.waiting_queue.sync_q.put(other)
                if other is request or not other.chunked_prefill_pending:
                    continue
                total_for_completion = (
                    other.get_prompt_length()
                    + other.sampling_params.max_tokens
                    + self.block_size
                    - 1
                ) // self.block_size
                total_required_blocks += max(
                    total_for_completion - len(other.block_table),
                    0,
                )

            if self.chunked_prefill_size is None:
                for paused_request in self._paused_running_requests:
                    paused_sequence_length = (
                        paused_request.get_prompt_length()
                        + paused_request.sampling_params.max_tokens
                    )
                    total_required_blocks += (
                        paused_sequence_length + self.block_size - 1
                    ) // self.block_size

            # Calculate blocks needed for the new request
            total_length = request.get_prompt_length() - num_local_computed_tokens
            total_length += request.sampling_params.max_tokens
            num_blocks_needed = (total_length + self.block_size - 1) // self.block_size
            total_required_blocks += num_blocks_needed

            # Include decode headroom for WAITING_FOR_REMOTE_KVS requests, which
            # hold prompt blocks but will also need decode blocks once promoted.
            total_required_blocks += self.pending_kv_decode_blocks

            # Include decode headroom for requests accepted earlier in this batch.
            total_required_blocks += current_prefill_extra_blocks

            if self.chunked_prefill_size is not None:
                return (
                    total_required_blocks
                    <= self.cache_manager.get_total_usable_blocks()
                )

            admission_limit = (
                self.cache_manager.num_blocks - self._kv_admission_reserve_blocks
            )
            return total_required_blocks <= admission_limit

        def _get_prefill_extra_blocks(self, request: InferenceRequest) -> int:
            total_length = request.get_prompt_length()
            total_length += request.sampling_params.max_tokens
            total_required_blocks = (
                total_length + self.block_size - 1
            ) // self.block_size
            return max(total_required_blocks - len(request.block_table), 0)

    def accept_model_output(self, requests, generations, physical_rows) -> None:
        """Qualify the whole returned batch using current paged ownership."""
        self._ensure_scheduler_thread()
        if physical_rows is not None or len(generations) != len(requests):
            raise RuntimeError("paged model output has incompatible cache bindings")
        if len({id(req) for req in requests}) != len(requests):
            raise RuntimeError("paged model output repeated a request")
        for req, generation in zip(requests, generations):
            if (
                generation is not None
                or self._active_requests.get(req.request_id) is not req
                or req._paged_completion_state != "active"
                or req.request_id in self.pending_free_blocks
            ):
                raise RuntimeError("paged model output does not own its request object")

    def commit_computed_tokens(
        self, request: InferenceRequest, num_computed_tokens: int
    ) -> None:
        if _v4_profile == "dynamic_offset":
            if self.enable_deepseek_v4_cache:
                self.cache_manager.recycle_before(
                    num_computed_tokens, request.block_table
                )
                self.state4_cache_manager.recycle_before(
                    num_computed_tokens, request.state4_block_table
                )
                self.state128_cache_manager.recycle_before(
                    num_computed_tokens, request.state128_block_table
                )
        if not self.enable_prefix_caching:
            return

        indexed_blocks = request.num_cache_indexed_blocks
        target_blocks = min(
            num_computed_tokens // self.block_size,
            len(request.block_table),
            len(request.block_hashes),
        )
        if target_blocks != indexed_blocks:
            request.num_cache_indexed_blocks = (
                self.cache_manager.publish_computed_blocks(
                    request.block_table,
                    request.block_hashes,
                    request.num_cache_indexed_blocks,
                    num_computed_tokens,
                )
            )
        if self.has_mamba_cache:
            self._maybe_snapshot_mamba_state(request, num_computed_tokens)

    def update_from_output(self, model_output):
        self._ensure_scheduler_thread()
        if self.connector is None or model_output.kv_connector_output is None:
            return

        finished_recving_req_ids = (
            getattr(model_output.kv_connector_output, "finished_recving", None) or []
        )
        finished_sending_req_ids = (
            getattr(model_output.kv_connector_output, "finished_sending", None) or []
        )
        failed_recving_req_ids = (
            getattr(model_output.kv_connector_output, "failed_recving", None) or []
        )
        invalid_block_ids = (
            getattr(model_output.kv_connector_output, "invalid_block_ids", None) or []
        )

        for req_id in finished_recving_req_ids:
            if req_id in self.pending_free_blocks:
                # Aborted request: transfer complete, now safe to free blocks.
                try:
                    self.cache_manager.free_blocks(self.pending_free_blocks[req_id])
                except BaseException:
                    self._completion_failed = True
                    raise
                del self.pending_free_blocks[req_id]
            elif req_id in self.remote_kv_requests:
                # Active request: mark ready for promotion in schedule().
                self.finished_receiving_kv_req_ids.add(req_id)
            # else: already processed or unknown, discard to avoid stale entries.
        for req_id in finished_sending_req_ids:
            if req_id in self.pending_free_blocks:
                try:
                    self.cache_manager.free_blocks(self.pending_free_blocks[req_id])
                except BaseException:
                    self._completion_failed = True
                    raise
                del self.pending_free_blocks[req_id]

        invalid_set = set(invalid_block_ids)
        for req_id in failed_recving_req_ids:
            req = self.remote_kv_requests.get(req_id)
            if req is None:
                continue

            self.failed_receiving_kv_req_ids.add(req_id)
            if req.has_multimodal_inputs:
                # A physical block boundary can split a media span. Recompute
                # the prompt until multimodal cache-boundary handling is supported.
                req.num_computed_tokens = 0
                continue

            trusted_boundary = req.num_local_cached_tokens
            start_block_idx = req.num_cache_indexed_blocks
            for block_idx, block_id in enumerate(
                req.block_table[start_block_idx:], start=start_block_idx
            ):
                if block_id in invalid_set:
                    trusted_boundary = min(
                        req.num_computed_tokens,
                        block_idx * self.block_size,
                    )
                    break
            req.num_computed_tokens = trusted_boundary

    def _maybe_log_stats(self) -> None:
        """Emit the periodic stats line when the interval elapsed; the
        counters, formatting and idle gate live in SchedulerStats."""
        self._stats.maybe_log(
            self.running_queue.sync_q.qsize(),
            self.waiting_queue.sync_q.qsize(),
            self.cache_manager,
            mamba_cache_manager=self.mamba_cache_manager,
            snapshot_manager=self.mamba_snapshot_pool,
        )

    def get_cache_stats(self) -> dict:
        """Get cache statistics."""
        stats = {
            "num_blocks": self.cache_manager.num_blocks,
            "block_size": self.cache_manager.block_size,
            "num_free_blocks": self.cache_manager.get_num_free_blocks(),
            "usable_blocks": self.cache_manager.get_total_usable_blocks(),
            "num_used_blocks": len(self.cache_manager.used_block_ids),
        }
        if self.mamba_cache_manager is not None:
            stats.update(
                {
                    "num_mamba_cache_blocks": self.mamba_cache_manager.num_blocks,
                    "num_free_mamba_cache_blocks": self.mamba_cache_manager.get_num_free_blocks(),
                    "num_used_mamba_cache_blocks": len(
                        self.mamba_cache_manager.used_block_ids
                    ),
                }
            )
        return stats
