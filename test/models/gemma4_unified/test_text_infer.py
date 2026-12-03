import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))

MODEL = os.environ.get("GEMMA4_UNIFIED_MODEL")
DEVICE = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")
PROMPTS = [
    "Hello, who are you?",
    "Explain RMSNorm in one sentence.",
    "What is 17 multiplied by 24?",
]


@unittest.skipUnless(MODEL, "set GEMMA4_UNIFIED_MODEL to run inference tests")
class TestGemma4UnifiedText(unittest.TestCase):
    def test_greedy_generation_on_target_device(self):
        from infinilm import _core as core
        from infinilm.llm import LLM

        self.assertGreaterEqual(core.get_device_count(DEVICE), 1)
        model = LLM(model=MODEL, device=DEVICE, backend="cpp")
        try:
            outputs = model.chat(
                messages=[
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                    for prompt in PROMPTS
                ]
            )
        finally:
            model.close()
        self.assertEqual(len(outputs), len(PROMPTS))
        self.assertTrue(all(isinstance(text, str) and text.strip() for text in outputs))


if __name__ == "__main__":
    unittest.main()
