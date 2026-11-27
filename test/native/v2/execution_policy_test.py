"""Unsupported V2 requests must fail before constructing rank workers."""

import json
import os
import unittest
from unittest.mock import patch

from infinilm import _core
from infinilm.cache import PagedKVCacheConfig
from infinilm.distributed import DistConfig
from infinilm.v2 import _native_v2


class ExecutionPolicyTest(unittest.TestCase):
    def construct(self, model, tp=1, graph=False):
        return _native_v2.NativeServingEngine(
            json.dumps({"model_type": model, "position_id_axes": 1}),
            DistConfig(tp)._underlying,
            _core.device("cuda", 0)._underlying.type,
            PagedKVCacheConfig(1),
            graph,
        )

    def test_no_unvalidated_model_even_in_reference_mode(self):
        for value in ("0", "1"):
            with (
                self.subTest(value=value),
                patch.dict(os.environ, INFINILM_V2_DISABLE_TICKETS=value),
            ):
                with self.assertRaisesRegex(
                    ValueError, "no optimized execution path for model_type=qwen2"
                ):
                    self.construct("qwen2")

    def test_no_silent_synchronous_mode(self):
        for options in ({"tp": 2}, {"graph": True}):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, "TP=1"),
            ):
                self.construct("llama", **options)


if __name__ == "__main__":
    unittest.main()
