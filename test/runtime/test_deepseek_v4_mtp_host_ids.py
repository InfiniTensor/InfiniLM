"""The MTP transport must not retain a borrowed result after the next replay."""

import unittest

from infinilm import _core as core
from infinilm._v4_profile import PROFILE
from infinilm.llm.model_runner.deepseek_v4_mtp_transport import _V4Transport


@unittest.skipUnless(PROFILE == "packed_int4", "Packed INT4 MTP snapshot")
class HostTokenSnapshotTest(unittest.TestCase):
    def test_offset_and_storage_reuse(self):
        data = [0, 17, 1 << 55, (1 << 63) - 1]
        ids = core.from_list(data, dtype=core.int64)
        view = ids.narrow(0, 1, 3)
        saved = _V4Transport._decode({"output_ids": view}, 3)
        self.assertEqual(view._underlying._host_ids(), tuple(data[1:]))
        ids.copy_(core.from_list([1, 2, 3, 4], dtype=core.int64))
        self.assertEqual(saved, (tuple(data[1:]), None))
        self.assertEqual(_V4Transport._decode({"output_ids": view}, 3)[0], (2, 3, 4))

    def test_general_conversion(self):
        ids = core.from_list([2, 3], dtype=core.int32)
        self.assertIsNone(ids._underlying._host_ids())
        self.assertEqual(_V4Transport._decode({"output_ids": ids}, 2)[0], (2, 3))
        matrix = core.from_list([[1, 2]], dtype=core.int64)
        self.assertIsNone(matrix._underlying._host_ids())

    def test_invalid_return(self):
        for data, expected in (([1, 2], 1), ([1, -1], 2)):
            ids = core.from_list(data, dtype=core.int64)
            with self.assertRaises(RuntimeError):
                _V4Transport._decode({"output_ids": ids}, expected)
