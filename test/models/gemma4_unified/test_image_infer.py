import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))

MODEL = os.environ.get("GEMMA4_UNIFIED_MODEL")
IMAGE = os.environ.get("GEMMA4_UNIFIED_IMAGE")
DEVICE = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")


@unittest.skipUnless(
    MODEL and IMAGE,
    "set GEMMA4_UNIFIED_MODEL and GEMMA4_UNIFIED_IMAGE to run image tests",
)
class TestGemma4UnifiedImage(unittest.TestCase):
    def test_single_image_and_text(self):
        from infinilm import _core as core
        from infinilm.llm import LLM, SamplingParams

        self.assertGreaterEqual(
            core.get_device_count("nvidia" if DEVICE == "cuda" else DEVICE), 1
        )
        model = LLM(
            model_path=MODEL,
            device=DEVICE,
            max_tokens=128,
            dtype="bfloat16",
            cache_type="static",
            static_cache_capacity=1,
            max_cache_len=2048,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )
        try:
            outputs = model.chat(
                messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": IMAGE}},
                                {
                                    "type": "text",
                                    "text": "Describe the image in one sentence.",
                                },
                            ],
                        }
                    ]
                ],
                sampling_params=SamplingParams(
                    max_tokens=128, temperature=0.0, top_p=1.0, top_k=1
                ),
                use_tqdm=False,
            )
        finally:
            model.close()
        self.assertTrue(outputs and outputs[0].outputs[0].text.strip())

    def test_multiple_images_do_not_crash(self):
        from infinilm.llm import LLM, SamplingParams

        model = LLM(
            model_path=MODEL,
            device=DEVICE,
            max_tokens=128,
            dtype="bfloat16",
            cache_type="static",
            static_cache_capacity=1,
            max_cache_len=2048,
            temperature=0.0,
            top_p=1.0,
            top_k=1,
        )
        try:
            outputs = model.chat(
                messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": IMAGE}},
                                {"type": "image_url", "image_url": {"url": IMAGE}},
                                {"type": "text", "text": "Compare these images."},
                            ],
                        }
                    ]
                ],
                sampling_params=SamplingParams(
                    max_tokens=128, temperature=0.0, top_p=1.0, top_k=1
                ),
                use_tqdm=False,
            )
        finally:
            model.close()
        self.assertTrue(outputs and outputs[0].outputs[0].text.strip())


if __name__ == "__main__":
    unittest.main()
