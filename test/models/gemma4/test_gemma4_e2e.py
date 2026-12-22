import json
import os
import unittest
from pathlib import Path


@unittest.skipUnless(
    os.environ.get("GEMMA4_MODEL_PATH"),
    "Set GEMMA4_MODEL_PATH to run Gemma 4 end-to-end GPU tests",
)
class TestGemma4EndToEnd(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        from infinilm.llm import LLM, SamplingParams

        cls.model_path = Path(os.environ["GEMMA4_MODEL_PATH"]).resolve()
        cls.config = json.loads(
            (cls.model_path / "config.json").read_text(encoding="utf-8")
        )
        cls.device = os.environ.get("GEMMA4_DEVICE", "mars")
        cls.eval_dir = (
            Path(os.environ["GEMMA4_EVAL_DIR"]).resolve()
            if os.environ.get("GEMMA4_EVAL_DIR")
            else None
        )
        cls.has_audio = bool(cls.config.get("audio_config"))
        cls.has_vision = bool(cls.config.get("vision_config"))
        cls.torch = torch
        cls.SamplingParams = SamplingParams
        cls.llm = LLM(
            model_path=str(cls.model_path),
            device=cls.device,
            dtype="bfloat16",
            tensor_parallel_size=1,
            cache_type="paged",
            attn_backend="paged-attn",
            num_blocks=int(os.environ.get("GEMMA4_NUM_BLOCKS", "512")),
            enable_graph=True,
            enable_prefix_caching=True,
        )

    def test_text_greedy_determinism(self):
        messages = [
            [{"role": "user", "content": "只输出一个数字：3 + 4 = ?"}],
            [{"role": "user", "content": "只输出一个英文单词：法国的首都是哪个城市？"}],
        ]
        sp = self.SamplingParams(temperature=0.0, top_k=1, max_tokens=32)
        outputs = self.llm.chat(messages, sampling_params=sp)
        self.assertEqual(len(outputs), 2)
        self.assertIn("7", outputs[0].outputs[0].text)
        self.assertIn("paris", outputs[1].outputs[0].text.lower())

    def test_single_and_multi_image(self):
        if not self.has_vision or self.eval_dir is None:
            self.skipTest("Vision config or GEMMA4_EVAL_DIR not available")
        img1 = str((self.eval_dir / "assets/images/pikachu.jpg").resolve())
        img2 = str((self.eval_dir / "assets/images/highway.png").resolve())
        sp = self.SamplingParams(temperature=0.0, top_k=1, max_tokens=64)

        single = self.llm.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "What is in this image?"},
                        {"type": "image_url", "image_url": {"url": img1}},
                    ],
                }
            ],
            sampling_params=sp,
        )
        self.assertTrue(single[0].outputs[0].text.strip())

        multi = self.llm.chat(
            [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Briefly compare both images."},
                        {"type": "image_url", "image_url": {"url": img1}},
                        {"type": "image_url", "image_url": {"url": img2}},
                    ],
                }
            ],
            sampling_params=sp,
        )
        self.assertTrue(multi[0].outputs[0].text.strip())

    def test_wav_and_mp3_audio(self):
        if not self.has_audio or self.eval_dir is None:
            self.skipTest("Audio config or GEMMA4_EVAL_DIR not available")
        wav_path = str((self.eval_dir / "assets/audio/bajie.wav").resolve())
        mp3_path = str(
            (self.eval_dir / "assets/audio/Trump_WEF_2018_10s.mp3").resolve()
        )
        sp = self.SamplingParams(temperature=0.0, top_k=1, max_tokens=64)

        for audio_path in (wav_path, mp3_path):
            out = self.llm.chat(
                [
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": "请转录并总结这段音频。"},
                            {"type": "audio_url", "audio_url": {"url": audio_path}},
                        ],
                    }
                ],
                sampling_params=sp,
            )
            self.assertTrue(
                out[0].outputs[0].text.strip(), f"Empty output for {audio_path}"
            )


if __name__ == "__main__":
    unittest.main()
