import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))

MODEL = os.environ.get("GEMMA4_UNIFIED_MODEL")
AUDIO = os.environ.get("GEMMA4_UNIFIED_AUDIO")
DEVICE = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")


@unittest.skipUnless(
    MODEL and AUDIO,
    "set GEMMA4_UNIFIED_MODEL and GEMMA4_UNIFIED_AUDIO to run audio tests",
)
class TestGemma4UnifiedAudio(unittest.TestCase):
    def test_audio_and_text(self):
        from infinilm import _core as core
        from infinilm.llm import LLM

        self.assertGreaterEqual(core.get_device_count(DEVICE), 1)
        model = LLM(model=MODEL, device=DEVICE, backend="cpp")
        try:
            outputs = model.chat(
                messages=[
                    [
                        {
                            "role": "user",
                            "content": [
                                {"type": "audio_url", "audio_url": {"url": AUDIO}},
                                {
                                    "type": "text",
                                    "text": "Transcribe the audio in one sentence.",
                                },
                            ],
                        }
                    ]
                ]
            )
        finally:
            model.close()
        self.assertTrue(outputs and outputs[0].strip())


if __name__ == "__main__":
    unittest.main()
