import json
import os
import sys
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO / "python"))

MODEL = os.environ.get("GEMMA4_UNIFIED_MODEL")
DEVICE = os.environ.get("GEMMA4_UNIFIED_DEVICE", "metax")
TEXT_PROMPTS = [
    json.loads(line)
    for line in (Path(__file__).parent / "gemma4_unified_prompts.jsonl")
    .read_text(encoding="utf-8")
    .splitlines()
    if line.strip()
]


@unittest.skipUnless(MODEL, "set GEMMA4_UNIFIED_MODEL to run inference tests")
class TestGemma4UnifiedText(unittest.TestCase):
    def test_greedy_generation_on_target_device(self):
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
                    [{"role": "user", "content": [{"type": "text", "text": prompt}]}]
                    for prompt in TEXT_PROMPTS
                ],
                sampling_params=SamplingParams(
                    max_tokens=128, temperature=0.0, top_p=1.0, top_k=1
                ),
                use_tqdm=False,
            )
        finally:
            model.close()
        self.assertEqual(len(outputs), len(TEXT_PROMPTS))
        texts = [output.outputs[0].text for output in outputs]
        self.assertTrue(all(isinstance(text, str) and text.strip() for text in texts))


if __name__ == "__main__":
    unittest.main()
