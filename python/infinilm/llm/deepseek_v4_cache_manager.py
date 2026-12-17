from bisect import bisect_left
from collections.abc import Sequence
from typing import List

from .cache_manager import EMPTY_BLOCK_HASH, BlockManager


class SlidingWindowBlockManager:
    """Paged slots for a cache whose old logical blocks become unreachable."""

    def __init__(
        self,
        num_blocks: int,
        block_size: int,
        sliding_window: int,
        *,
        reserve_null_block: bool = False,
    ):
        if sliding_window <= 0:
            raise ValueError("sliding_window must be positive")
        self.manager = BlockManager(
            num_blocks=num_blocks,
            block_size=block_size,
            reserve_null_block=reserve_null_block,
        )
        self.block_size = block_size
        self.sliding_window = sliding_window

    @property
    def num_blocks(self) -> int:
        return self.manager.num_blocks

    @property
    def used_block_ids(self):
        return self.manager.used_block_ids

    @property
    def blocks(self):
        return self.manager.blocks

    def _allocate_block(self) -> int:
        if not self.manager.can_allocate(1) and not self.manager.try_free_blocks(1):
            raise RuntimeError("No available sliding-window cache blocks")
        return self.manager._allocate_block().block_id

    def _release_block(self, block_id: int) -> None:
        if block_id < 0:
            return
        block = self.manager.blocks[block_id]
        if block.ref_count <= 0:
            return
        block.ref_count -= 1
        if block.ref_count == 0:
            self.manager._deallocate_block(block_id)

    def recycle_before(self, processed_tokens: int, table: List[int]) -> None:
        skipped_tokens = max(0, processed_tokens - self.sliding_window + 1)
        skipped_blocks = skipped_tokens // self.block_size
        if skipped_blocks <= 0:
            return
        # Only a leading prefix has been released inside the computed
        # region. Unallocated suffix pages lie beyond the recycle range.
        skipped_blocks = min(skipped_blocks, len(table))
        if not skipped_blocks or table[skipped_blocks - 1] < 0:
            return
        first_real_block = bisect_left(
            table, True, hi=skipped_blocks, key=lambda block: block >= 0
        )
        for block_idx in range(first_real_block, skipped_blocks):
            self._release_block(table[block_idx])
            table[block_idx] = -1

    def allocate_slots(
        self,
        num_new_tokens: int,
        num_computed_tokens: int = 0,
        cached_block_table: List[int] | None = None,
    ) -> tuple[List[int], List[int]] | None:
        if num_new_tokens < 0 or num_computed_tokens < 0:
            raise ValueError("token counts must be non-negative")
        total_tokens = num_computed_tokens + num_new_tokens
        end_block = (total_tokens + self.block_size - 1) // self.block_size
        if cached_block_table is not None:
            if len(cached_block_table) > end_block:
                return None
            # Publish safe eviction of already-computed pages even if the
            # subsequent allocation cannot satisfy the request.
            self.recycle_before(num_computed_tokens, cached_block_table)
        table = list(cached_block_table or [])
        table.extend([-1] * (end_block - len(table)))
        first_new_block = num_computed_tokens // self.block_size
        missing = sum(block < 0 for block in table[first_new_block:end_block])
        if not self.manager.can_allocate(missing) and not self.manager.try_free_blocks(
            missing
        ):
            return None
        for block_idx in range(first_new_block, end_block):
            if table[block_idx] < 0:
                table[block_idx] = self._allocate_block()

        slots = []
        for token_idx in range(num_computed_tokens, total_tokens):
            block_idx, offset = divmod(token_idx, self.block_size)
            slots.append(table[block_idx] * self.block_size + offset)
        return table, slots

    def append_slot(
        self, block_table: List[int], num_tokens: int
    ) -> tuple[List[int], int]:
        if num_tokens > 0:
            # A running decode extends the logical table by at most one
            # page. Reuse the list instead of cloning the expired prefix.
            page, offset = divmod(num_tokens - 1, self.block_size)
            if len(block_table) in (page, page + 1):
                self.recycle_before(num_tokens - 1, block_table)
                if page == len(block_table):
                    block_table.append(self._allocate_block())
                elif block_table[page] < 0:
                    block_table[page] = self._allocate_block()
                return block_table, block_table[page] * self.block_size + offset

        result = self.allocate_slots(1, num_tokens - 1, block_table)
        if result is None:
            raise RuntimeError("No available sliding-window cache blocks")
        table, slots = result
        block_table[:] = table
        return block_table, slots[0]

    def append_slots(
        self, block_table: List[int], start_num_tokens: int, num_slots: int
    ) -> tuple[List[int], List[int]]:
        if num_slots < 0:
            raise ValueError("num_slots must be non-negative")
        if num_slots == 0:
            return block_table, []
        if start_num_tokens <= 0:
            raise ValueError("start_num_tokens must be greater than 0")

        max_num_tokens = start_num_tokens + num_slots - 1
        required_blocks = (max_num_tokens + self.block_size - 1) // self.block_size
        original_size = len(block_table)
        if num_slots == 1 and required_blocks == original_size:
            offset = (start_num_tokens - 1) % self.block_size
            return block_table, [block_table[-1] * self.block_size + offset]
        try:
            while len(block_table) < required_blocks:
                block_table.append(-1)
            for block_idx in range(original_size, required_blocks):
                if block_table[block_idx] < 0:
                    block_table[block_idx] = self._allocate_block()

            slots = []
            for token_idx in range(start_num_tokens - 1, max_num_tokens):
                block_idx, block_offset = divmod(token_idx, self.block_size)
                slots.append(block_table[block_idx] * self.block_size + block_offset)
        except BaseException:
            for block_idx in range(original_size, len(block_table)):
                block_id = block_table[block_idx]
                if block_id >= 0:
                    self._release_block(block_id)
                    block_table[block_idx] = -1
            raise
        return block_table, slots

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
        for block_id in discarded_block_ids:
            if block_id < 0:
                continue
            if not 0 <= block_id < self.num_blocks:
                raise RuntimeError(f"invalid provisional block id {block_id}")
            block = self.manager.blocks[block_id]
            if block_id not in self.manager.used_block_ids or block.ref_count != 1:
                raise RuntimeError(
                    f"provisional block {block_id} must be privately owned"
                )
            if block.hash != EMPTY_BLOCK_HASH:
                raise RuntimeError(
                    f"provisional block {block_id} must not be published"
                )

        if keep_num_tokens % self.block_size != 0:
            retained_block_id = block_table[keep_blocks - 1]
            if retained_block_id < 0:
                raise RuntimeError(
                    "retained partial sliding-window block must be allocated"
                )
            if not 0 <= retained_block_id < self.num_blocks:
                raise RuntimeError(f"invalid retained block id {retained_block_id}")
            retained_block = self.manager.blocks[retained_block_id]
            if (
                retained_block_id not in self.manager.used_block_ids
                or retained_block.ref_count != 1
            ):
                raise RuntimeError(
                    f"retained partial block {retained_block_id} must be privately owned"
                )
            if retained_block.hash != EMPTY_BLOCK_HASH:
                raise RuntimeError(
                    f"retained partial block {retained_block_id} must not be published"
                )

        # Reservation validation does not need a copy of the retained prefix.
        return keep_blocks, discarded_block_ids

    def truncate_blocks_many(self, block_tables, keep_lengths):
        if len(block_tables) != len(keep_lengths):
            raise ValueError("one retained length is required per block table")
        plans = [
            self._validate_truncate_blocks(table, length)
            for table, length in zip(block_tables, keep_lengths)
        ]
        # Keep publication independent of the speculative tables. Slicing a
        # list already makes a private snapshot, including for an empty tail.
        retained = [
            table[:keep] if type(table) is list else list(table[:keep])
            for table, (keep, _) in zip(block_tables, plans)
        ]
        discarded = [page for _, pages in plans for page in pages if page >= 0]
        if not discarded:
            return retained
        retired = set(discarded)
        if len(discarded) != len(retired):
            raise RuntimeError("verification reservations overlap discarded pages")
        if any(not retired.isdisjoint(table) for table in retained):
            raise RuntimeError("verification would release another row's retained page")
        for block_id in discarded:
            self._release_block(block_id)
        return retained

    def release_provisional_blocks(self, block_ids: Sequence[int]) -> None:
        self.manager.release_provisional_blocks(
            [block for block in block_ids if block >= 0]
        )

    def free_table(self, block_table: Sequence[int]) -> None:
        for block_id in block_table:
            self._release_block(block_id)

    def free_blocks(self, block_table: Sequence[int]) -> None:
        self.free_table(block_table)

    def get_num_free_blocks(self) -> int:
        return self.manager.get_num_free_blocks()

    def get_total_usable_blocks(self) -> int:
        return self.manager.get_total_usable_blocks()
