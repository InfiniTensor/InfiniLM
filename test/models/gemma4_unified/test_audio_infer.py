"""Audio + text forward smoke test for gemma4_unified (competition gate 16.3).

Exercises the encoder-free audio path (embedding_projection 3840x640 -> token
scatter) and the full unified decoder.  Skips with an explicit reason without
a harness and checkpoint.  Device / no-CPU-fallback assertions are delegated
to the harness op trace.
"""

import unittest

from _infer_support import infer_prerequisites, run_modality


class AudioInferTest(unittest.TestCase):
    def test_audio_forward_finite_logits(self):
        reason = infer_prerequisites()
        if reason:
            self.skipTest(reason)
        finite, std = run_modality("audio")
        self.assertTrue(finite, "audio forward produced non-finite logits")
        self.assertGreater(
            std, 1.0, f"audio logits std={std} too small for real weights"
        )


if __name__ == "__main__":
    unittest.main()
