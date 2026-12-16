"""Device-side snapshot pool for linear-attention (mamba/GDN) prefix caching.

A hybrid model recomputes its recurrent state on every prefill, which makes
long agent contexts pay the full prefill cost on every turn. This pool lets a
finished request's recurrent state (one row per linear-attention layer, per
TP rank) be snapshotted at a block boundary and attached to the KV prefix
cache. A later request whose prompt hashes to that prefix restores the
snapshot into a freshly allocated state row and starts its prefill from the
cached boundary instead of the zero state.

Snapshot slots map to rows reserved at the tail of the live state pool
(indexed by ``MambaCacheManager``), so save/restore are plain row copies
issued through the engine on every TP rank. A snapshot is evicted when the
KV blocks it is attached to are all evicted; the caller owns that coupling
(see Scheduler).
"""

import logging
from collections import deque
from typing import Set

logger = logging.getLogger(__name__)


def model_supports_state_snapshots(hf_config: dict) -> bool:
    """True when the model's linear-attention layers live in per-layer
    ssm/conv pools the engine's COPY_MAMBA_STATE can copy.

    Mirrors the C++ config handling (qwen3_next_for_causal_lm.cpp):
    qwen3-next / qwen3.5 declare ``layer_types`` directly or synthesize
    them from ``full_attention_interval`` (every interval-th layer is
    full attention, the rest linear), while kimi_k3 synthesizes them at
    runtime from ``linear_attn_config.kda_layers`` (config.json carries
    only the KDA layer indexes). A pure ``mamba`` model has neither and
    routes its state through kv_cache_vec instead, so snapshots are
    unrecoverable.
    """
    cfg = hf_config.get("text_config", hf_config)
    layer_types = cfg.get("layer_types") or []
    if "linear_attention" in layer_types:
        return True
    linear_attn = cfg.get("linear_attn_config") or {}
    if linear_attn.get("kda_layers"):
        return True
    # No explicit layer_types: mirror the C++ per-layer derivation from
    # full_attention_interval exactly (1-based layer i is full attention
    # iff i % interval == 0, linear otherwise).
    interval = cfg.get("full_attention_interval")
    layers = cfg.get("num_hidden_layers")
    try:
        interval = int(interval)
        layers = int(layers)
    except (TypeError, ValueError):
        return False
    if interval < 1 or layers < 1:
        return False
    linear_count = layers - layers // interval
    return linear_count > 0


# Snapshot slots reserved from the state pool tail, sized for a 27B
# hybrid model with TP=8. The reservation is capped at pool size - 2
# (zero-state row + at least one request row) by MambaSnapshotManager;
# the MambaCacheManager reserves this many tail rows up front.
DEFAULT_SNAPSHOT_SLOTS = 32
# Small state pools must not hand most of their rows to snapshots: the
# snapshot tail never holds more than a quarter of the pool (and never
# pushes request rows below the two-row minimum). Large pools keep the
# full DEFAULT_SNAPSHOT_SLOTS.
SNAPSHOT_MAX_POOL_FRACTION = 4


class MambaCacheManager:
    """Manage request ownership of Mamba state cache rows.

    Row 0 is reserved as the permanent zero state. Request-owned rows are
    allocated from [1, num_blocks - reserved_tail_rows); the tail rows host
    prefix state snapshots and never join the request allocation pool.
    """

    ZERO_STATE_INDEX = 0

    def __init__(self, num_blocks: int, reserved_tail_rows: int = 0):
        if num_blocks < 2 + reserved_tail_rows:
            raise ValueError("mamba cache pool size must exceed reserved snapshot rows")
        self.num_blocks = num_blocks
        self.reserved_tail_rows = reserved_tail_rows
        self.free_block_ids: deque[int] = deque(
            range(1, num_blocks - reserved_tail_rows)
        )
        self.used_block_ids: Set[int] = set()

    def can_allocate(self) -> bool:
        return bool(self.free_block_ids)

    def allocate(self) -> int | None:
        if not self.free_block_ids:
            return None
        block_id = self.free_block_ids.popleft()
        self.used_block_ids.add(block_id)
        return block_id

    def free(self, block_id: int | None) -> None:
        if block_id is None or block_id == self.ZERO_STATE_INDEX:
            return
        if block_id >= self.num_blocks - self.reserved_tail_rows:
            raise ValueError("cannot free a reserved snapshot row")
        if block_id not in self.used_block_ids:
            return
        self.used_block_ids.remove(block_id)
        self.free_block_ids.append(block_id)

    def get_num_free_blocks(self) -> int:
        return len(self.free_block_ids)


class MambaSnapshotPool:
    """Fixed set of snapshot slots, each holding one state per layer."""

    def __init__(self, num_snapshots: int):
        if num_snapshots < 0:
            raise ValueError("num_snapshots must be non-negative")
        self.num_snapshots = num_snapshots
        # slot -> BlockHash of the prefix block boundary the snapshot ends at
        self.slot_hashes: list[object | None] = [None] * num_snapshots
        # hash -> slot; a hash keeps at most one snapshot (latest wins)
        self.hash_to_slot: dict[object, int] = {}
        # free-slot stack; snapshot 0 is not special, all slots are usable
        self._free_slots: list[int] = list(range(num_snapshots))

    def save(
        self,
        block_hash,
        copy_row_fn,
    ) -> int | None:
        """Snapshot a finished request's state rows and index them by hash.

        ``copy_row_fn(snapshot_slot)`` must copy every linear-attention
        layer's state row for ``mamba_cache_index`` into snapshot slot
        ``snapshot_slot`` (device-to-device, one op per layer).

        Returns the snapshot slot, or None when the pool is full or this
        hash is already cached (a hash maps to one snapshot; the first
        wins, later duplicates add nothing).
        """
        if block_hash in self.hash_to_slot:
            return None
        if not self._free_slots:
            return None
        slot = self._free_slots.pop()
        try:
            copy_row_fn(slot)
        except Exception:
            # Roll the reservation back so the slot stays usable.
            self._free_slots.append(slot)
            raise
        self.hash_to_slot[block_hash] = slot
        self.slot_hashes[slot] = block_hash
        return slot

    def restore(self, block_hash, copy_row_fn) -> int | None:
        """Copy a cached snapshot into a live state row for a cache hit.

        ``copy_row_fn(snapshot_slot)`` must copy the snapshot slot's rows
        into the request's freshly allocated state row (device-to-device).

        Returns the snapshot slot used, or None when this prefix has no
        snapshot (caller must fall back to a zero-state prefill).
        """
        slot = self.hash_to_slot.get(block_hash)
        if slot is None:
            return None
        copy_row_fn(slot)
        return slot

    def evict_for_hash(self, block_hash) -> int | None:
        """Drop the snapshot for a hash whose KV blocks were all evicted.

        Returns the freed slot, or None when nothing was cached.
        """
        slot = self.hash_to_slot.pop(block_hash, None)
        if slot is None:
            return None
        self.slot_hashes[slot] = None
        self._free_slots.append(slot)
        return slot

    def has_snapshot(self, block_hash) -> bool:
        """True when this prefix boundary holds a cached state snapshot."""
        return block_hash in self.hash_to_slot

    def get_num_free_slots(self) -> int:
        return len(self._free_slots)


class MambaSnapshotManager:
    """Facade binding a snapshot pool to one device state pool.

    Owns the details the scheduler must not re-derive at call sites:

    - slot -> row conversion: snapshot slots are pool indexes
      [0, reserved); the device rows are the state pool's reserved tail
      [num_blocks - reserved, num_blocks). Passing a slot as a row index
      would clobber live request rows (and eventually the zero-state
      row) on save and read arbitrary request state on restore.
    - warn-once bookkeeping for pool-too-small / pool-full episodes.
    - save/restore/hit counters and the eviction hook the KV block
      manager calls when a prefix's last block leaves the cache.

    ``copy_rows(src_row, dst_row)`` is the injected engine callback
    (fan-out to every TP rank); the manager never touches tensors.
    """

    def __init__(
        self,
        state_pool,
        copy_rows,
        num_slots: int = DEFAULT_SNAPSHOT_SLOTS,
        block_size: int = 1,
    ):
        self.block_size = max(1, int(block_size))
        # The snapshot tail must never exceed the rows the state pool
        # actually reserved: slots beyond it would map onto live request
        # rows. A MambaCacheManager publishes its reservation; a bare
        # pool falls back to the two-row minimum cap.
        reserved_cap = getattr(state_pool, "reserved_tail_rows", None)
        if reserved_cap is None:
            reserved_cap = state_pool.num_blocks - 2
        reserved = max(0, min(num_slots, reserved_cap))
        self._reserved = reserved
        self._base_row = state_pool.num_blocks - reserved
        self._copy_rows = copy_rows
        self.pool = MambaSnapshotPool(reserved) if reserved else None
        self._warned = False
        # Counters for the scheduler's periodic stats line; the manager
        # does not log by itself so the scheduler owns the cadence.
        self.saves = 0
        self.restores = 0
        if reserved < num_slots:
            logger.warning(
                "Mamba state pool too small for %d snapshot slots; running with %d",
                num_slots,
                reserved,
            )

    # Rows the MambaCacheManager must hold back at construction so the
    # snapshot reservation can never starve request rows below the pool
    # minimum; create() re-clamps against the same cap.
    DEFAULT_RESERVATION_CAP = DEFAULT_SNAPSHOT_SLOTS

    @classmethod
    def create(
        cls,
        state_pool,
        *,
        enabled: bool,
        supports_snapshots: bool,
        copy_rows,
        num_slots: int = DEFAULT_SNAPSHOT_SLOTS,
        block_size: int = 1,
    ):
        """Build a manager, or None when snapshots cannot apply.

        The reservation never starves request rows below the state pool's
        own minimum: it scales down for small pools instead of failing
        startup (that clamp is the single source of truth for sizing).
        Disabled, unsupported, or zero-reservation inputs all yield None.
        """
        if not enabled or not supports_snapshots:
            return None
        # Mirror the constructor cap: slots may never exceed the rows the
        # state pool reserved for snapshots (its tail), or slot->row
        # conversion would land on live request rows.
        reserved_cap = getattr(state_pool, "reserved_tail_rows", None)
        if reserved_cap is None:
            reserved_cap = state_pool.num_blocks - 2
        num_slots = max(0, min(num_slots, reserved_cap))
        if num_slots == 0:
            return None
        return cls(
            state_pool,
            copy_rows=copy_rows,
            num_slots=num_slots,
            block_size=block_size,
        )

    @property
    def reserved_rows(self) -> int:
        return self._reserved

    def has_snapshot(self, block_hash) -> bool:
        return self.pool is not None and self.pool.has_snapshot(block_hash)

    def snapshotted_prefix_within(self, block_hashes, max_blocks: int) -> int:
        """Longest snapshotted full-block prefix bounded by ``max_blocks``.

        The bound must be the KV hit actually pinned by
        ``get_computed_blocks`` (prompt_len - 1 capped): a boundary beyond
        it has no pinned block, so restoring it would resume into blocks
        the engine will re-prefill anyway - and ``restore_hit`` then
        fails loudly because that boundary's snapshot does not exist.
        """
        if self.pool is None:
            return 0
        limit = min(max_blocks, len(block_hashes))
        for length in range(limit, 0, -1):
            if self.pool.has_snapshot(block_hashes[length - 1]):
                return length
        return 0

    def save_at_boundary(self, request, num_computed_tokens: int, block_hashes) -> None:
        """Snapshot a request's state row at a block-aligned boundary.

        Follows SGLang's per-chunk checkpoint timing: the state row stays
        owned by the request until it finishes. The row covers
        ``num_computed_tokens``, but the boundary hash only claims full
        blocks, so storing a row that covers more than its key would
        poison the snapshot (a later request would double-count the
        tokens past the boundary in its recurrent state). Only aligned
        commits - where the row content and the boundary coincide - may
        snapshot. Hash-disabled requests (multimodal) have no boundary
        hash to key on and are skipped.
        """
        if self.pool is None:
            return
        boundary_blocks = num_computed_tokens // self.block_size
        if num_computed_tokens != boundary_blocks * self.block_size:
            return
        if boundary_blocks == 0 or request.mamba_cache_index is None:
            return
        if boundary_blocks > len(block_hashes):
            return
        boundary_hash = block_hashes[boundary_blocks - 1]
        if self.pool.has_snapshot(boundary_hash):
            return
        if self.pool.get_num_free_slots() == 0:
            # Evictions only free slots when whole prefixes leave the KV
            # cache, so a full pool silently disables new snapshots. Warn
            # once per full episode; re-arm when a slot frees.
            if not self._warned:
                if self.pool.num_snapshots == 0:
                    logger.warning(
                        "Mamba state pool too small for prefix snapshots; "
                        "prefix caching is disabled for mamba requests"
                    )
                else:
                    logger.warning(
                        "Mamba snapshot pool is full (%d slots); new "
                        "prefixes will not be cached until old prefixes "
                        "are evicted",
                        self.pool.num_snapshots,
                    )
                self._warned = True
            return
        row = request.mamba_cache_index
        slot = self.pool.save(
            boundary_hash,
            lambda snapshot_slot: self._copy_rows(row, self._base_row + snapshot_slot),
        )
        if slot is not None:
            self.saves += 1

    def restore_into(self, block_hash, request) -> bool:
        """Copy a cached snapshot into the request's fresh state row.

        Returns True when the snapshot existed and was restored. A False
        return means the caller must fall back to a zero-state prefill;
        where the KV hit was truncated to a snapshotted boundary, a False
        here is a broken invariant (the boundary block is pinned, so the
        eviction hook cannot have fired) and the caller should fail
        loudly rather than run with reused KV and a dirty row.
        """
        if self.pool is None:
            return False
        slot = self.pool.hash_to_slot.get(block_hash)
        if slot is None:
            return False
        self._copy_rows(self._base_row + slot, request.mamba_cache_index)
        self.restores += 1
        return True

    def truncate_prefill_hit(self, request, block_manager):
        """Pin the longest cached KV prefix, then shrink the hit to the
        longest snapshotted boundary.

        Returns ``(block_table, num_local_computed_tokens)``. A mamba
        request may only reuse a KV prefix up to a block boundary whose
        recurrent state snapshot exists: boundaries without a snapshot
        restore to a zero state, silently discarding the reused prefix's
        recurrent context, so with no manager (unsupported model) the hit
        is dropped entirely. Blocks released as the hit shrinks are freed
        through the block manager; the surviving boundary stays pinned.
        """
        if self.pool is None:
            return [], 0
        block_table, _ = block_manager.get_computed_blocks(
            request.block_hashes, request.get_prompt_length() - 1
        )
        # Only boundaries the KV hit actually pinned are eligible: the
        # pinned table is capped at prompt_len - 1 (the last block is
        # never reused), so a snapshot beyond it is unreachable.
        keep = self.snapshotted_prefix_within(request.block_hashes, len(block_table))
        while len(block_table) > keep:
            # Unpinned blocks are released as the hit boundary shrinks;
            # re-pin on the final one.
            block_manager.free_blocks([block_table.pop()])
        if not block_table:
            return [], 0
        return block_table, len(block_table) * self.block_size

    def restore_hit(self, request, num_local_computed_tokens):
        """Restore the boundary snapshot into the request's state row.

        Call after the request's mamba row is allocated (the copy
        destination); the two-phase split exists because the scheduler
        allocates KV blocks and the state row between hit resolution and
        forward. A miss on a snapshotted boundary is a broken invariant -
        the boundary block is pinned, so the eviction hook cannot have
        fired - and raises rather than running with reused KV plus a
        dirty state row.
        """
        if num_local_computed_tokens <= 0:
            return
        # The restored row must cover exactly the boundary hash's tokens:
        # an unaligned count would key the restore to a boundary the row
        # overshoots, double-counting the extra tokens downstream.
        assert num_local_computed_tokens % self.block_size == 0, (
            "mamba snapshot restore requires a block-aligned token count"
        )
        hit_hash = request.block_hashes[
            num_local_computed_tokens // self.block_size - 1
        ]
        if not self.restore_into(hit_hash, request):
            raise RuntimeError(
                "mamba snapshot for prefix boundary "
                f"{num_local_computed_tokens} vanished before restore"
            )

    def on_prefix_evicted(self, block_hash) -> int | None:
        """Drop the snapshot for a hash whose KV blocks were all evicted;
        re-arms the pool-full warning when a slot frees."""
        slot = self.pool.evict_for_hash(block_hash) if self.pool else None
        if slot is not None:
            self._warned = False
        return slot

    def stats_line(self) -> str | None:
        """One-line summary for the periodic stats log, or None when the
        manager is inactive."""
        if self.pool is None:
            return None
        return "%d saved, %d restored, %d slots free" % (
            self.saves,
            self.restores,
            self.pool.get_num_free_slots(),
        )

    def reset_stats(self) -> None:
        self.saves = 0
        self.restores = 0


def build_mamba_caches(
    *,
    has_mamba_cache: bool,
    enable_prefix_caching: bool,
    supports_snapshots: bool,
    num_mamba_cache_blocks: int | None,
    num_blocks: int,
    block_size: int,
    copy_rows,
):
    """Build the state-row pool and its snapshot manager, or (None, None).

    Owns every sizing decision the scheduler used to inline: the pool-row
    default, the tail reservation (only when prefix caching can use it)
    and the capability gating. The scheduler keeps a single call site.
    """
    if not has_mamba_cache:
        return None, None
    pool_rows = num_mamba_cache_blocks or max(2, num_blocks // 4)
    # Reserve a snapshot tail only when the model can actually use it: an
    # unsupported model would idle the rows for the process lifetime
    # (concurrency visibly shrinks on small pools - e.g. a 128-block KV
    # config gives a 32-row state pool, where reserving 30 left one
    # request row and max batch collapsed to 1). The tail also never
    # exceeds a quarter of the pool so snapshot capacity scales with
    # pool size instead of crowding out concurrent requests; create()
    # re-clamps against the same caps.
    reserved_tail = 0
    if enable_prefix_caching and supports_snapshots:
        reserved_tail = max(
            0,
            min(
                MambaSnapshotManager.DEFAULT_RESERVATION_CAP,
                pool_rows // SNAPSHOT_MAX_POOL_FRACTION,
                pool_rows - 2,
            ),
        )
    cache_manager = MambaCacheManager(pool_rows, reserved_tail_rows=reserved_tail)
    snapshot_manager = MambaSnapshotManager.create(
        cache_manager,
        enabled=enable_prefix_caching,
        supports_snapshots=supports_snapshots,
        copy_rows=copy_rows,
        block_size=block_size,
    )
    return cache_manager, snapshot_manager
