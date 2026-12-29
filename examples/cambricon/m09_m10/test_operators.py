"""CPU checks for the optional Cambricon review helpers."""

import unittest
from pathlib import Path

try:
    import torch
except ImportError:
    torch = None

from operators import Int8OutputProjection, TransposedDecodeLinear


@unittest.skipIf(torch is None, "PyTorch is an optional test dependency.")
class DecodeLayoutTests(unittest.TestCase):
    def test_decode_layout_preserves_weights(self):
        for dtype in (torch.bfloat16, torch.float16):
            with self.subTest(dtype=dtype), torch.inference_mode():
                weight = torch.arange(45).reshape(5, 9).to(dtype) / 32
                original = weight.clone()
                x = torch.arange(63).reshape(7, 9).to(dtype) / 64
                helper = TransposedDecodeLinear(weight)
                actual = helper(x, decode=True)
                expected = torch.nn.functional.linear(x, weight)
                torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.002)
                self.assertTrue(helper.transposed.is_contiguous())
                self.assertTrue(torch.equal(weight, original))

    def test_bias_uses_default_path(self):
        weight = torch.ones(3, 4, dtype=torch.float16)
        bias = torch.arange(3, dtype=torch.float16)
        x = torch.ones(2, 4, dtype=torch.float16)
        helper = TransposedDecodeLinear(weight, bias)
        self.assertIsNone(helper.transposed)
        torch.testing.assert_close(
            helper(x, decode=True), torch.nn.functional.linear(x, weight, bias)
        )

    def test_prefill_and_noncontiguous_input_use_default_path(self):
        weight = torch.arange(12, dtype=torch.float16).reshape(3, 4)
        helper = TransposedDecodeLinear(weight)
        x = torch.ones(4, 2, dtype=torch.float16).T
        self.assertFalse(x.is_contiguous())
        for decode in (False, True):
            torch.testing.assert_close(
                helper(x, decode=decode), torch.nn.functional.linear(x, weight)
            )

    def test_unsupported_precision_does_not_prepare_decode_weights(self):
        helper = TransposedDecodeLinear(torch.ones(3, 4))
        self.assertIsNone(helper.transposed)


@unittest.skipIf(torch is None, "PyTorch is an optional test dependency.")
class ProjectionFallbackTests(unittest.TestCase):
    def test_cpu_fallback_does_not_load_mlu_library(self):
        class Provider:
            def __init__(self):
                self.calls = []

            def scaled_quantize(self, x, smooth, **kwargs):
                self.calls.append("quantize")
                return x.to(torch.int8), torch.ones(x.shape[0])

            def scaled_matmul(self, q, weight, scale, weight_scale, dtype, *args):
                self.calls.append("matmul")
                return (q.float() @ weight.float().T).to(dtype)

        provider = Provider()
        helper = Int8OutputProjection(provider, Path("not-installed.so"))
        x = torch.ones(7, 4, dtype=torch.bfloat16)
        weight = torch.ones(3, 4, dtype=torch.int8)
        result = helper(x, torch.ones(4), weight, torch.ones(3))
        self.assertEqual(provider.calls, ["quantize", "matmul"])
        self.assertIsNone(helper.library)
        self.assertEqual(result.shape, (7, 3))
        self.assertEqual(result.dtype, x.dtype)


if __name__ == "__main__":
    unittest.main()
