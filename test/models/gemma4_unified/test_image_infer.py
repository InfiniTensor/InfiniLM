"""Image + text forward smoke test for gemma4_unified (competition gate 16.3).

Exercises the vision embedder (LayerNorm + position embedding + projection)
and the image-token scatter path, then the full unified decoder.  Image
projection must stay resident on the accelerator; that device assertion lives
in the harness op trace.  Skips with an explicit reason without a harness and
checkpoint.
"""

import unittest

from _infer_support import infer_prerequisites, run_modality


class ImageInferTest(unittest.TestCase):
    def test_image_forward_finite_logits(self):
        reason = infer_prerequisites()
        if reason:
            self.skipTest(reason)
        finite, std = run_modality("image")
        self.assertTrue(finite, "image forward produced non-finite logits")
        self.assertGreater(
            std, 1.0, f"image logits std={std} too small for real weights"
        )


if __name__ == "__main__":
    unittest.main()
