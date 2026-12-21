"""The mapped Engram loader can be tested without registering accelerator memory."""

import ctypes as ct
import gc
import unittest
from contextlib import nullcontext
from unittest.mock import Mock, patch

from infinilm.v2.models import engram_host


class HostEngramTest(unittest.TestCase):
    def setUp(self):
        self.lib = Mock()
        self.lib.hipHostRegister.return_value = 0
        self.lib.hipHostUnregister.return_value = 0
        for mock in (
            patch.object(engram_host.ct, "CDLL", return_value=self.lib),
            patch.object(engram_host.torch.cuda, "current_device", return_value=2),
            patch.object(engram_host.torch.cuda, "device", return_value=nullcontext()),
        ):
            mock.start()
            self.addCleanup(mock.stop)

    def test_registration_lifetime(self):
        def alias(dst, addr, flags):
            # A HIP device alias need not equal the host address.
            ct.cast(dst, ct.POINTER(ct.c_void_p))[0] = addr.value + 4096
            return 0

        self.lib.hipHostGetDevicePointer.side_effect = alias
        shard = engram_host.HostEngramShard((5, 8), 2, lambda t: t.fill_(37))
        addr, size, flags = self.lib.hipHostRegister.call_args.args
        self.assertEqual((size.value, flags), (40, 2))
        self.assertEqual(ct.string_at(addr, size.value), bytes([37]) * 40)
        self.assertEqual(shard.mapped_device_ptr, addr.value + 4096)
        self.lib.hipHostUnregister.assert_not_called()
        del shard
        gc.collect()
        self.lib.hipHostUnregister.assert_called_once_with(addr)

    def test_failure_after_registration(self):
        self.lib.hipHostGetDevicePointer.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "hipHostGetDevicePointer"):
            engram_host.HostEngramShard((2, 8), 2, lambda t: t.zero_())
        self.lib.hipHostUnregister.assert_called_once()

    def test_failure_before_registration(self):
        self.lib.hipHostRegister.return_value = 1
        with self.assertRaisesRegex(RuntimeError, "hipHostRegister"):
            engram_host.HostEngramShard((2, 8), 2, lambda t: t.zero_())
        self.lib.hipHostGetDevicePointer.assert_not_called()
        self.lib.hipHostUnregister.assert_not_called()
