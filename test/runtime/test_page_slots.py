"""Paged slot mapping must follow logical page order, including partial pages."""

import unittest

from infinilm.llm.cache_manager import BlockManager


class PageSlotTest(unittest.TestCase):
    def test_recomputed_suffix(self):
        table = [3, 0, 2, 1]
        for size in (1, 3, 16, 256):
            manager = BlockManager(len(table), size)
            expected = [page * size + i for page in table for i in range(size)]
            for start in (0, 1, size - 1, size, size + 1, len(expected)):
                for stop in (0, start, start + 1, 2 * size, len(expected)):
                    stop = min(stop, len(expected))
                    with self.subTest(size=size, start=start, stop=stop):
                        self.assertEqual(
                            manager.update_blocks_slot(table, start, stop),
                            expected[start:stop],
                        )

    def test_allocate_after_cached_prefix(self):
        manager = BlockManager(5, 4)
        prefix, _ = manager.allocate_slots(4)
        table, slots = manager.allocate_slots(7, 6, prefix)
        self.assertEqual(len(prefix), 1)
        self.assertEqual(len(table), 4)
        self.assertEqual(slots, [4 * table[i // 4] + i % 4 for i in range(6, 13)])
        self.assertEqual(manager.allocate_slots(0, 4, prefix), (prefix, []))
        self.assertIsNone(manager.allocate_slots(9))


if __name__ == "__main__":
    unittest.main()
