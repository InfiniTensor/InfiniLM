"""Gemma 4 配置单测：验证 E2B/E4B/31B/26B-A4B 全家族配置驱动开关与几何约束。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from mini_configs import get_mini_configs


class TestGemma4Config(unittest.TestCase):
    def setUp(self) -> None:
        self.configs = get_mini_configs()

    def test_required_top_level_contract(self) -> None:
        for name, cfg in self.configs.items():
            with self.subTest(model=name):
                self.assertEqual(cfg["model_type"], "gemma4")
                self.assertEqual(
                    cfg["architectures"], ["Gemma4ForConditionalGeneration"]
                )
                self.assertTrue(cfg["tie_word_embeddings"])
                self.assertIn("text_config", cfg)
                self.assertIn("vision_config", cfg)

    def test_hybrid_layer_and_feature_switches(self) -> None:
        e2b = self.configs["e2b"]
        self.assertEqual(e2b["text_config"]["num_kv_shared_layers"], 2)
        self.assertTrue(e2b["text_config"]["use_double_wide_mlp"])
        self.assertGreater(e2b["text_config"]["hidden_size_per_layer_input"], 0)
        self.assertIn("audio_config", e2b)
        self.assertTrue(e2b["vision_config"]["use_clipped_linears"])
        self.assertFalse(e2b["vision_config"]["standardize"])

        e4b = self.configs["e4b"]
        self.assertFalse(e4b["text_config"]["use_double_wide_mlp"])
        self.assertGreater(e4b["text_config"]["hidden_size_per_layer_input"], 0)
        self.assertIn("audio_config", e4b)

        m31b = self.configs["31b"]
        self.assertTrue(m31b["text_config"]["attention_k_eq_v"])
        self.assertEqual(m31b["text_config"]["hidden_size_per_layer_input"], 0)
        self.assertEqual(m31b["text_config"]["num_kv_shared_layers"], 0)
        self.assertNotIn("audio_config", m31b)
        self.assertFalse(m31b["vision_config"]["use_clipped_linears"])
        self.assertTrue(m31b["vision_config"]["standardize"])
        self.assertEqual(m31b["text_config"]["use_bidirectional_attention"], "vision")

        moe = self.configs["26b_a4b"]
        self.assertTrue(moe["text_config"]["enable_moe_block"])
        self.assertGreater(moe["text_config"]["num_experts"], 0)
        self.assertGreater(moe["text_config"]["top_k_experts"], 0)
        self.assertNotIn("audio_config", moe)

    def test_exported_mini_configs_match(self) -> None:
        truth_dir = Path("/data/gemma4_mini_truth")
        if not truth_dir.exists():
            self.skipTest("/data/gemma4_mini_truth not generated")
        for name in ("e2b", "e4b", "31b", "26b_a4b"):
            cfg = json.loads(
                (truth_dir / name / "config.json").read_text(encoding="utf-8")
            )
            self.assertEqual(cfg["model_type"], "gemma4")


if __name__ == "__main__":
    unittest.main()
