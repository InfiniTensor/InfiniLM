"""Text-only forward smoke test for gemma4_unified (competition gate 16.3).

Executes the real native harness on a Gemma-4 checkpoint when available and
asserts the 48-layer text forward produces finite logits with a healthy
standard deviation (the real-weight signature: std in the tens, not ~0.5 of
random weights).  Skips with an explicit reason on a source-only checkout.
Operator-level device / no-CPU-fallback assertions are part of the harness op
trace, not re-implemented here.
"""

import unittest

from _infer_support import infer_prerequisites, run_modality


class TextInferTest(unittest.TestCase):
    def test_text_forward_finite_logits(self):
        reason = infer_prerequisites()
        if reason:
            self.skipTest(reason)
        finite, std = run_modality("text")
        self.assertTrue(finite, "text forward produced non-finite logits")
        self.assertGreater(
            std, 1.0, f"text logits std={std} too small for real weights"
        )


if __name__ == "__main__":
    unittest.main()
