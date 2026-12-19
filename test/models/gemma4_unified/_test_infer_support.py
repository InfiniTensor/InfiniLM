"""Internal checks for _infer_support parsing logic (not part of the 5 gates)."""

import os
import unittest
from pathlib import Path
from unittest.mock import patch

import _infer_support as support


class InferSupportTest(unittest.TestCase):
    def test_parse_finite_pass_line(self):
        fake = "device=mars:0\nLOGITS text n=262144 finite=PASS min=-151 max=178 mean=8.2 std=28.1388"
        with patch.object(support.subprocess, "run") as run:
            run.return_value.stdout = fake
            run.return_value.stderr = ""
            run.return_value.returncode = 0
            with patch.object(support, "harness_path", return_value=Path("/tmp/h")):
                finite, std = support.run_modality("text")
        self.assertTrue(finite)
        self.assertAlmostEqual(std, 28.1388)

    def test_parse_finite_fail_line(self):
        fake = (
            "device=mars:0\nLOGITS image n=262144 finite=FAIL min=nan max=nan std=nan"
        )
        with patch.object(support.subprocess, "run") as run:
            run.return_value.stdout = fake
            run.return_value.stderr = ""
            run.return_value.returncode = 0
            with patch.object(support, "harness_path", return_value=Path("/tmp/h")):
                finite, _ = support.run_modality("image")
        self.assertFalse(finite)

    def test_missing_verdict_raises_instead_of_silently_passing(self):
        with patch.object(support.subprocess, "run") as run:
            run.return_value.stdout = "no verdict here"
            run.return_value.stderr = ""
            run.return_value.returncode = 1
            with patch.object(support, "harness_path", return_value=Path("/tmp/h")):
                with self.assertRaises(AssertionError):
                    support.run_modality("audio")

    def test_prerequisites_skip_when_no_harness(self):
        with patch.object(support, "harness_path", return_value=None):
            self.assertIn("no gemma4 native harness", support.infer_prerequisites())

    def test_wrong_device_raises(self):
        fake = "device=gpu:0\nLOGITS text n=262144 finite=PASS std=1.0"
        with patch.object(support.subprocess, "run") as run:
            run.return_value.stdout = fake
            run.return_value.stderr = ""
            run.return_value.returncode = 0
            with patch.object(support, "harness_path", return_value=Path("/tmp/h")):
                with patch.dict(os.environ, {"GEMMA4_EXPECT_DEVICE": "mars"}):
                    with self.assertRaises(AssertionError):
                        support.run_modality("text")


if __name__ == "__main__":
    unittest.main()
