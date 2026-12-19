"""Paged KV cache allocation and source-agnostic prefix lookup."""

from collections import deque
from collections.abc import Sequence
from typing import Dict, List, Set

from infinilm._v4_profile import PROFILE as _v4_profile
from infinilm.llm.nsa_paged_owner import allocation_before_reset
from infinilm.llm.prefix_cache import (
    EMPTY_BLOCK_HASH,
    BlockHash,
)


class Block:
    """Control-plane metadata for one physical KV cache page."""

    def __init__(self, block_id: int):
        self.block_id = block_id
        self.ref_count = 0
        self.hash: BlockHash = EMPTY_BLOCK_HASH
        self.allocation_generation: int = 0

    def __repr__(self) -> str:
        return f"Block(id={self.block_id}, ref={self.ref_count}, hash={self.hash})"

    def reset(self) -> None:
        self.ref_count = 1
        self.hash = EMPTY_BLOCK_HASH

    def free(self) -> None:
        self.ref_count = 0
        self.hash = EMPTY_BLOCK_HASH


class BlockManager:
    """Manage physical paged-cache blocks and published prefix hashes."""

    if _v4_profile in ("channel_int8", "packed_int4"):

        def __init__(self, num_blocks: int, block_size: int, *, nsa_owner_clock=None):
            if num_blocks <= 0 or block_size <= 0:
                raise ValueError("num_blocks and block_size must be positive")
            self.num_blocks = num_blocks
            self.block_size = block_size
            self._nsa_owner_clock = nsa_owner_clock

            self.blocks: List[Block] = [Block(i) for i in range(num_blocks)]
            self.hash_to_block_ids: Dict[BlockHash, Set[int]] = {}
            self._reclaimable_block_ids: Set[int] = set()
            self.recycle_window_tail = False
            self.free_block_ids: deque[int] = deque(range(num_blocks))
            self.used_block_ids: Set[int] = set()
            # Set by the scheduler when mamba snapshots are active: called with
            # a block hash whose last KV block was just evicted.
            self.snapshot_evict_hook = None
    elif _v4_profile == "dynamic_offset":

        def __init__(
            self,
            num_blocks: int,
            block_size: int,
            *,
            nsa_owner_clock=None,
            reserve_null_block: bool = False,
        ):
            if num_blocks <= 0 or block_size <= 0:
                raise ValueError("num_blocks and block_size must be positive")
            self.num_blocks = num_blocks
            self.block_size = block_size
            self._nsa_owner_clock = nsa_owner_clock

            self.blocks: List[Block] = [Block(i) for i in range(num_blocks)]
            self.hash_to_block_ids: Dict[BlockHash, Set[int]] = {}
            if reserve_null_block and num_blocks < 2:
                raise ValueError("KV pool needs a page in addition to its null page")
            self.free_block_ids: deque[int] = deque(
                range(int(reserve_null_block), num_blocks)
            )
            self.used_block_ids: Set[int] = set()
            # Set by the scheduler when mamba snapshots are active: called with
            # a block hash whose last KV block was just evicted.
            self.snapshot_evict_hook = None
    else:

        def __init__(self, num_blocks: int, block_size: int, *, nsa_owner_clock=None):
            if num_blocks <= 0 or block_size <= 0:
                raise ValueError("num_blocks and block_size must be positive")
            self.num_blocks = num_blocks
            self.block_size = block_size
            self._nsa_owner_clock = nsa_owner_clock

            self.blocks: List[Block] = [Block(i) for i in range(num_blocks)]
            self.hash_to_block_ids: Dict[BlockHash, Set[int]] = {}
            self.free_block_ids: deque[int] = deque(range(num_blocks))
            self.used_block_ids: Set[int] = set()
            # Set by the scheduler when mamba snapshots are active: called with
            # a block hash whose last KV block was just evicted.
            self.snapshot_evict_hook = None

    def __repr__(self) -> str:
        return (
            f"BlockManager(blocks={self.num_blocks}, block_size={self.block_size}, "
            f"free={len(self.free_block_ids)}, used={len(self.used_block_ids)})"
        )

    def _allocate_block(self) -> Block:
        block_id = self.free_block_ids[0]
        block = self.blocks[block_id]
        assert block.ref_count == 0, f"Block {block_id} ref_count not zero"
        if self._nsa_owner_clock is not None:
            allocation_before_reset(self._nsa_owner_clock, block)
        self.free_block_ids.popleft()
        block.reset()
        self.used_block_ids.add(block_id)
        return block

    def _remove_block_hash(self, block: Block) -> None:
        if block.hash == EMPTY_BLOCK_HASH:
            return
        block_ids = self.hash_to_block_ids.get(block.hash)
        if block_ids is None or block.block_id not in block_ids:
            raise RuntimeError(
                f"block {block.block_id} hash metadata is missing from the prefix index"
            )
        block_ids.remove(block.block_id)
        if not block_ids:
            del self.hash_to_block_ids[block.hash]
            # The last KV block carrying this prefix boundary is gone, so a
            # state snapshot pinned to it is unreachable: drop it too.
            if self.snapshot_evict_hook is not None:
                self.snapshot_evict_hook(block.hash)
        block.hash = EMPTY_BLOCK_HASH

    def _deallocate_block(self, block_id: int) -> None:
        block = self.blocks[block_id]
        assert block.ref_count == 0, (
            f"Block {block_id} ref_count not zero, cannot deallocate"
        )
        self._remove_block_hash(block)
        block.free()
        self.used_block_ids.remove(block_id)
        if _v4_profile in ("channel_int8", "packed_int4"):
            self._reclaimable_block_ids.discard(block_id)
        if _v4_profile == "packed_int4" and self.recycle_window_tail:
            # Also recycle unpublished speculative pages before fresh pages.
            self.free_block_ids.appendleft(block_id)
        else:
            self.free_block_ids.append(block_id)

    def can_allocate(self, num_required_blocks: int) -> bool:
        return len(self.free_block_ids) >= num_required_blocks

    def get_num_free_blocks(self) -> int:
        return len(self.free_block_ids)

    def get_total_usable_blocks(self) -> int:
        if _v4_profile in ("channel_int8", "packed_int4"):
            return len(self.free_block_ids) + len(self._reclaimable_block_ids)
        else:
            freeable_used_blocks = sum(
                1
                for block_id in self.used_block_ids
                if self.blocks[block_id].ref_count == 0
            )
            return len(self.free_block_ids) + freeable_used_blocks

    def get_computed_blocks(
        self,
        block_hashes: Sequence[BlockHash],
        max_cache_hit_tokens: int,
    ) -> tuple[List[int], int]:
        """Pin the longest consecutive cached prefix identified by hashes."""
        max_hit_blocks = min(
            len(block_hashes), max(0, max_cache_hit_tokens) // self.block_size
        )
        cached_block_table: List[int] = []
        for block_idx in range(max_hit_blocks):
            block_hash = block_hashes[block_idx]
            block_ids = self.hash_to_block_ids.get(block_hash)
            if not block_ids:
                break
            block_id = next(iter(block_ids))
            block = self.blocks[block_id]
            assert block.hash == block_hash and block_id in self.used_block_ids
            if _v4_profile in ("channel_int8", "packed_int4"):
                self._reclaimable_block_ids.discard(block_id)
            block.ref_count += 1
            cached_block_table.append(block_id)
        return cached_block_table, len(cached_block_table) * self.block_size

    if _v4_profile == "dynamic_offset":

        def allocate_slots(
            self,
            num_new_tokens: int,
            num_computed_tokens: int = 0,
            cached_block_table: List[int] | None = None,
            *,
            allow_partial_last_block: bool = False,
        ) -> tuple[List[int], List[int]] | None:
            """Allocate physical blocks without publishing prefix hashes."""
            if num_new_tokens < 0 or num_computed_tokens < 0:
                raise ValueError("token counts must be non-negative")
            cached_block_table = cached_block_table or []
            block_table = list(cached_block_table)
            cached_tokens = len(block_table) * self.block_size
            # DeepSeek V4 compression pages span multiple base prefill chunks.
            # An existing table can therefore own the partially filled last page.
            minimum_computed = (
                max(cached_tokens - self.block_size + 1, 0)
                if allow_partial_last_block
                else cached_tokens
            )
            if num_computed_tokens < minimum_computed:
                raise ValueError(
                    "num_computed_tokens cannot precede the cached block boundary"
                )

            total_tokens = num_computed_tokens + num_new_tokens
            total_blocks = (total_tokens + self.block_size - 1) // self.block_size
            num_blocks_needed = total_blocks - len(block_table)

            if not self.can_allocate(num_blocks_needed):
                if not self.try_free_blocks(num_blocks_needed):
                    return None

            for _ in range(num_blocks_needed):
                block_table.append(self._allocate_block().block_id)

            slot_mapping = []
            for token_idx in range(num_computed_tokens, total_tokens):
                block_idx = token_idx // self.block_size
                block_offset = token_idx % self.block_size
                slot_mapping.append(
                    block_table[block_idx] * self.block_size + block_offset
                )
            return block_table, slot_mapping
    else:

        def allocate_slots(
            self,
            num_new_tokens: int,
            num_computed_tokens: int = 0,
            cached_block_table: List[int] | None = None,
        ) -> tuple[List[int], List[int]] | None:
            """Allocate physical blocks without publishing prefix hashes."""
            if num_new_tokens < 0 or num_computed_tokens < 0:
                raise ValueError("token counts must be non-negative")
            cached_block_table = cached_block_table or []
            block_table = list(cached_block_table)
            cached_tokens = len(block_table) * self.block_size
            if num_computed_tokens < cached_tokens:
                raise ValueError(
                    "num_computed_tokens cannot precede the cached block boundary"
                )

            total_tokens = num_computed_tokens + num_new_tokens
            total_blocks = (total_tokens + self.block_size - 1) // self.block_size
            num_blocks_needed = total_blocks - len(block_table)

            if not self.can_allocate(num_blocks_needed):
                if not self.try_free_blocks(num_blocks_needed):
                    return None

            for _ in range(num_blocks_needed):
                block_table.append(self._allocate_block().block_id)

            slot_mapping = []
            for token_idx in range(num_computed_tokens, total_tokens):
                block_idx = token_idx // self.block_size
                block_offset = token_idx % self.block_size
                slot_mapping.append(
                    block_table[block_idx] * self.block_size + block_offset
                )
            return block_table, slot_mapping

    def append_slots(
        self, block_table: List[int], start_num_tokens: int, num_slots: int
    ) -> tuple[List[int], List[int]]:
        """Append contiguous provisional slots for speculative verification."""
        if num_slots < 0:
            raise ValueError("num_slots must be non-negative")
        if num_slots == 0:
            return block_table, []
        if start_num_tokens <= 0:
            raise ValueError("start_num_tokens must be greater than 0")
        expected_blocks = (start_num_tokens + self.block_size - 2) // self.block_size
        if len(block_table) != expected_blocks:
            raise ValueError(
                "start_num_tokens must immediately follow the allocated logical length"
            )

        max_num_tokens = start_num_tokens + num_slots - 1
        required_blocks = (max_num_tokens + self.block_size - 1) // self.block_size
        additional_blocks = max(required_blocks - len(block_table), 0)
        if _v4_profile in ("channel_int8", "packed_int4"):
            if additional_blocks == 0:
                first, offset = divmod(start_num_tokens - 1, self.block_size)
                if offset + num_slots <= self.block_size:
                    start = block_table[first] * self.block_size + offset
                    return block_table, list(range(start, start + num_slots))
        if not self.can_allocate(additional_blocks) and not self.try_free_blocks(
            additional_blocks
        ):
            raise RuntimeError("No available cache blocks")

        original_size = len(block_table)
        try:
            for _ in range(additional_blocks):
                block = self._allocate_block()
                try:
                    block_table.append(block.block_id)
                except BaseException:
                    block.ref_count = 0
                    self._deallocate_block(block.block_id)
                    raise

            slots = []
            for num_tokens in range(start_num_tokens, start_num_tokens + num_slots):
                token_idx = num_tokens - 1
                block_idx, block_offset = divmod(token_idx, self.block_size)
                slots.append(block_table[block_idx] * self.block_size + block_offset)
        except BaseException:
            # No device submission has happened: retire only this reservation.
            for block_id in block_table[original_size:]:
                self.blocks[block_id].ref_count = 0
                self._deallocate_block(block_id)
            del block_table[original_size:]
            raise
        return block_table, slots

    if _v4_profile in ("channel_int8", "packed_int4"):

        def allocate_private_blocks(self, count: int) -> list[int]:
            """Allocate unpublished pages for an isolated verification."""
            if not self.can_allocate(count) and not self.try_free_blocks(count):
                raise RuntimeError(
                    "No available cache blocks for packed NextN branches"
                )
            pages = [0] * count
            allocated = 0
            try:
                for index in range(count):
                    pages[index] = self._allocate_block().block_id
                    allocated += 1
            except BaseException:
                self.release_private_blocks(pages[:allocated])
                raise
            return pages

        def has_private_unpublished_pages(self, pages: Sequence[int]) -> bool:
            return len(pages) == len(set(pages)) and all(
                page in self.used_block_ids
                and self.blocks[page].ref_count == 1
                and self.blocks[page].hash == EMPTY_BLOCK_HASH
                for page in pages
            )

        def release_private_blocks(self, pages: Sequence[int]) -> None:
            if not self.has_private_unpublished_pages(pages):
                raise RuntimeError("packed NextN scratch pages must be privately owned")
            for page in pages:
                self.blocks[page].ref_count = 0
                self._deallocate_block(page)

    def _validate_truncate_blocks(self, block_table, keep_num_tokens):
        if keep_num_tokens <= 0:
            raise ValueError("keep_num_tokens must be greater than 0")
        capacity = len(block_table) * self.block_size
        if keep_num_tokens > capacity:
            raise ValueError(
                f"keep_num_tokens={keep_num_tokens} exceeds block table capacity={capacity}"
            )

        keep_blocks = (keep_num_tokens + self.block_size - 1) // self.block_size
        discarded_block_ids = block_table[keep_blocks:]

        # Validate the complete mutation set first so a malformed speculative
        # table cannot be only partially released.
        for block_id in discarded_block_ids:
            if not 0 <= block_id < self.num_blocks:
                raise RuntimeError(f"invalid provisional block id {block_id}")
            block = self.blocks[block_id]
            if block_id not in self.used_block_ids or block.ref_count != 1:
                raise RuntimeError(
                    f"provisional block {block_id} must be privately owned"
                )
            if block.hash != EMPTY_BLOCK_HASH:
                raise RuntimeError(
                    f"provisional block {block_id} must not be published"
                )

        if keep_num_tokens % self.block_size != 0:
            retained_block_id = block_table[keep_blocks - 1]
            if not 0 <= retained_block_id < self.num_blocks:
                raise RuntimeError(f"invalid retained block id {retained_block_id}")
            retained_block = self.blocks[retained_block_id]
            if (
                retained_block_id not in self.used_block_ids
                or retained_block.ref_count != 1
            ):
                raise RuntimeError(
                    f"retained partial block {retained_block_id} must be privately owned"
                )
            if retained_block.hash != EMPTY_BLOCK_HASH:
                raise RuntimeError(
                    f"retained partial block {retained_block_id} must not be published"
                )
        if _v4_profile == "dynamic_offset":
            # Reservation validation does not need a copy of the retained prefix.
            return keep_blocks, discarded_block_ids
        else:
            return list(block_table[:keep_blocks]), discarded_block_ids

    def truncate_blocks_many(self, block_tables, keep_lengths):
        """Validate the whole verification batch before releasing any page."""
        if len(block_tables) != len(keep_lengths):
            raise ValueError("one retained length is required per block table")
        plans = [
            self._validate_truncate_blocks(table, length)
            for table, length in zip(block_tables, keep_lengths)
        ]
        if _v4_profile == "dynamic_offset":
            # Keep publication independent of the speculative tables. Slicing a
            # list already makes a private snapshot, including for an empty tail.
            retained = [
                table[:keep] if type(table) is list else list(table[:keep])
                for table, (keep, _) in zip(block_tables, plans)
            ]
        discarded = [page for _, pages in plans for page in pages]
        if _v4_profile in ("channel_int8", "packed_int4"):
            if not discarded:
                return [table for table, _ in plans]
            if len(discarded) != len(set(discarded)):
                raise RuntimeError("verification reservations overlap discarded pages")
            retained = {page for table, _ in plans for page in table}
            if retained.intersection(discarded):
                raise RuntimeError(
                    "verification would release another row's retained page"
                )
        elif _v4_profile == "dynamic_offset":
            if not discarded:
                return retained
            retired = set(discarded)
            if len(discarded) != len(retired):
                raise RuntimeError("verification reservations overlap discarded pages")
            if any(not retired.isdisjoint(table) for table in retained):
                raise RuntimeError(
                    "verification would release another row's retained page"
                )
        else:
            if len(discarded) != len(set(discarded)):
                raise RuntimeError("verification reservations overlap discarded pages")
            retained = {page for table, _ in plans for page in table}
            if retained.intersection(discarded):
                raise RuntimeError(
                    "verification would release another row's retained page"
                )
        for block_id in discarded:
            self.blocks[block_id].ref_count = 0
            self._deallocate_block(block_id)
        if _v4_profile == "dynamic_offset":
            return retained
        else:
            return [table for table, _ in plans]

    def publish_computed_blocks(
        self,
        block_table: Sequence[int],
        block_hashes: Sequence[BlockHash],
        start_block: int,
        num_computed_tokens: int,
    ) -> int:
        """Publish newly computed full blocks and return the indexed boundary."""
        end_block = min(
            num_computed_tokens // self.block_size,
            len(block_table),
            len(block_hashes),
        )
        if not 0 <= start_block <= end_block:
            raise ValueError(
                f"invalid publish range: start_block={start_block}, end_block={end_block}"
            )
        for block_idx in range(start_block, end_block):
            block_id = block_table[block_idx]
            block = self.blocks[block_id]
            if block.hash != EMPTY_BLOCK_HASH:
                raise RuntimeError(
                    f"published block {block_id} cannot change its prefix hash"
                )

        for block_idx in range(start_block, end_block):
            block_id = block_table[block_idx]
            block = self.blocks[block_id]
            block_hash = block_hashes[block_idx]
            block.hash = block_hash
            self.hash_to_block_ids.setdefault(block_hash, set()).add(block_id)
        return end_block

    def validate_nsa_request_writes(self, requests, *, decode: bool) -> None:
        """NSA-only initial domain: private unpublished write pages, no batch sharing.

        Complete immutable prefix hits remain pinned; never implement COW by
        changing a refcount/hash. Decode batch sharing is excluded because
        physical compression writers do not deduplicate shared pages.
        """
        if self._nsa_owner_clock is None:
            return
        active_pages = set()
        raw_slots = set()
        for request in requests:
            if len(request.block_table) != len(set(request.block_table)):
                raise RuntimeError("NSA request contains duplicate physical pages")
            for page_id in request.block_table:
                if not 0 <= page_id < self.num_blocks:
                    raise RuntimeError("NSA request contains invalid physical page")
                page = self.blocks[page_id]
                if (
                    page_id not in self.used_block_ids
                    or page.ref_count <= 0
                    or not page.allocation_generation
                ):
                    raise RuntimeError("NSA request page lacks live owner generation")
                if decode and page_id in active_pages:
                    raise RuntimeError(
                        "NSA initial decode domain excludes shared physical prefix pages"
                    )
                active_pages.add(page_id)
            if not request.slot_mapping:
                raise RuntimeError("NSA owner requires actual scheduler slots")
            for slot in request.slot_mapping:
                if (
                    type(slot) is not int
                    or not 0 <= slot < self.num_blocks * self.block_size
                ):
                    raise RuntimeError("NSA owner slot out of range")
                page_id, _ = divmod(slot, self.block_size)
                if page_id not in request.block_table or slot in raw_slots:
                    raise RuntimeError(
                        "NSA owner slot/table mismatch or overlapping raw writers"
                    )
                page = self.blocks[page_id]
                if page.ref_count != 1 or page.hash != EMPTY_BLOCK_HASH:
                    raise RuntimeError(
                        "NSA raw write requires a private unpublished tail; COW absent"
                    )
                raw_slots.add(slot)

    def append_slot(
        self, block_table: List[int], num_tokens: int
    ) -> tuple[List[int], int]:
        """Allocate the slot used to compute the latest logical token."""
        if self._nsa_owner_clock is not None:
            expected = (
                (num_tokens + self.block_size - 2) // self.block_size
                if num_tokens > 0
                else -1
            )
            if (
                num_tokens <= 0
                or len(block_table) != expected
                or len(block_table) != len(set(block_table))
            ):
                raise RuntimeError("NSA append requires exact preceding logical table")
            if (num_tokens - 1) % self.block_size != 0:
                page_id = block_table[-1]
                if not 0 <= page_id < self.num_blocks:
                    raise RuntimeError("NSA append tail out of range")
                page = self.blocks[page_id]
                if (
                    page_id not in self.used_block_ids
                    or page.ref_count != 1
                    or page.hash != EMPTY_BLOCK_HASH
                ):
                    raise RuntimeError(
                        "NSA append requires private unpublished tail; COW absent"
                    )
        if (num_tokens - 1) % self.block_size == 0:
            if not self.free_block_ids and not self.try_free_blocks(1):
                raise RuntimeError("No available cache blocks")
            block_table.append(self._allocate_block().block_id)

        last_block_id = block_table[-1]
        offset = (num_tokens - 1) % self.block_size
        return block_table, last_block_id * self.block_size + offset

    if _v4_profile == "dynamic_offset":

        def release_provisional_blocks(self, block_ids: Sequence[int]) -> None:
            """Release unpublished pages that were never submitted to the device."""
            for block_id in block_ids:
                block = self.blocks[block_id]
                if block.ref_count != 1 or block.hash != EMPTY_BLOCK_HASH:
                    raise RuntimeError(
                        "provisional page must be privately owned and unpublished"
                    )
            for block_id in block_ids:
                self.blocks[block_id].ref_count = 0
                self._deallocate_block(block_id)

    def free_blocks(self, block_table: Sequence[int]) -> None:
        """Release request references while retaining computed blocks for reuse."""
        # In the compact, exclusive window, the resident mappings are at
        # the tail. Return them to the front of the free list first. Keeping
        # these as prefix candidates strands their device slots until FIFO
        # allocation wraps around the full compressed cache.
        recycle = _v4_profile == "packed_int4" and self.recycle_window_tail
        for block_id in (block_table if recycle else reversed(block_table)):
            block = self.blocks[block_id]
            assert block.ref_count > 0, "block ref_count must be greater than 0"
            block.ref_count -= 1
            if _v4_profile in ("channel_int8", "packed_int4"):
                if block.ref_count == 0:
                    if recycle:
                        self._deallocate_block(block_id)
                    else:
                        self._reclaimable_block_ids.add(block_id)

    def try_free_blocks(self, num_required: int) -> bool:
        """Evict unreferenced blocks until the requested capacity is available."""
        to_free = [
            block_id
            for block_id in self.used_block_ids
            if self.blocks[block_id].ref_count == 0
        ]
        for block_id in to_free:
            self._deallocate_block(block_id)
            if self.can_allocate(num_required):
                return True
        return self.can_allocate(num_required)

    def update_blocks_slot(
        self, block_table: List[int], num_computed_tokens: int, total_tokens: int
    ) -> List[int]:
        """Build slots for the recomputed suffix after a partial remote load."""
        if num_computed_tokens >= total_tokens:
            return []

        new_slot_mapping = []
        for token_idx in range(num_computed_tokens, total_tokens):
            block_idx = token_idx // self.block_size
            block_offset = token_idx % self.block_size
            new_slot_mapping.append(
                block_table[block_idx] * self.block_size + block_offset
            )
        return new_slot_mapping
