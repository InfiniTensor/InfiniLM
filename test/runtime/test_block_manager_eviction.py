"""Test prefix-cache eviction under allocation pressure."""

import unittest

from infinilm.llm.cache_manager import BlockManager
from infinilm.llm.prefix_cache import hash_block_tokens

BLOCK = 16


def publish(manager, hashes):
    tokens = len(hashes) * BLOCK
    table, _ = manager.allocate_slots(tokens)
    manager.publish_computed_blocks(table, hashes, 0, tokens)
    return table


class BlockManagerEvictionTest(unittest.TestCase):
    def test_reused_prefix_survives_pressure(self):
        manager = BlockManager(num_blocks=4, block_size=BLOCK)
        first = hash_block_tokens(list(range(BLOCK)))
        hot = [first, hash_block_tokens([1] * BLOCK, first)]
        cold = [hash_block_tokens([2] * BLOCK)]
        manager.free_blocks(publish(manager, hot))
        manager.free_blocks(publish(manager, cold))

        hit, tokens = manager.get_computed_blocks(hot, 2 * BLOCK)
        self.assertEqual(tokens, 2 * BLOCK)
        self.assertEqual(manager.get_total_usable_blocks(), 2)
        manager.free_blocks(hit)
        self.assertEqual(manager.get_total_usable_blocks(), 4)

        manager.allocate_slots(2 * BLOCK)
        self.assertEqual(manager.get_computed_blocks(cold, BLOCK), ([], 0))
        self.assertEqual(manager.get_computed_blocks(hot, 2 * BLOCK), (hit, 2 * BLOCK))

    def test_evict_tail_only_after_last_release(self):
        manager = BlockManager(num_blocks=3, block_size=BLOCK)
        first = hash_block_tokens([1] * BLOCK)
        hashes = [first, hash_block_tokens([2] * BLOCK, first)]
        table = publish(manager, hashes)
        shared, _ = manager.get_computed_blocks(hashes, 2 * BLOCK)
        manager.free_blocks(table)
        self.assertEqual(manager.get_total_usable_blocks(), 1)
        self.assertFalse(manager.try_free_blocks(2))

        manager.free_blocks(shared)
        self.assertTrue(manager.try_free_blocks(1))
        self.assertEqual(manager.get_num_free_blocks(), 1)
        self.assertTrue(manager.try_free_blocks(2))
        self.assertEqual(manager.get_num_free_blocks(), 2)
        self.assertEqual(manager.get_total_usable_blocks(), 3)
        self.assertEqual(
            manager.get_computed_blocks(hashes, 2 * BLOCK), (table[:1], BLOCK)
        )

    def test_snapshot_survives_until_last_copy_is_evicted(self):
        manager = BlockManager(num_blocks=2, block_size=BLOCK)
        evicted = []
        manager.snapshot_evict_hook = evicted.append
        hashes = [hash_block_tokens([1] * BLOCK)]
        first = publish(manager, hashes)
        second = publish(manager, hashes)
        manager.free_blocks(first)
        manager.free_blocks(second)
        self.assertTrue(manager.try_free_blocks(1))
        self.assertEqual(evicted, [])
        self.assertTrue(manager.try_free_blocks(2))
        self.assertEqual(evicted, hashes)


if __name__ == "__main__":
    unittest.main()
