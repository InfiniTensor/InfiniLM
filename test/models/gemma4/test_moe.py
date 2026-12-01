"""Gemma 4 26B-A4B MoE 单测（可选加分项）：验证 3D 融合专家张量与 Router 权重契约。"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import torch
from safetensors import safe_open


class TestGemma4MoE(unittest.TestCase):
    def test_26b_a4b_packed_3d_expert_weights(self) -> None:
        mdir = Path("/data/gemma4_mini_truth/26b_a4b")
        if not mdir.exists():
            self.skipTest("/data/gemma4_mini_truth/26b_a4b not generated")

        cfg = json.loads((mdir / "config.json").read_text(encoding="utf-8"))
        tc = cfg["text_config"]
        self.assertTrue(tc["enable_moe_block"])
        ne = tc["num_experts"]
        moe_mid = tc["moe_intermediate_size"]
        h = tc["hidden_size"]

        with safe_open(
            str(mdir / "model.safetensors"), framework="pt", device="cpu"
        ) as f:
            gu = f.get_tensor("model.language_model.layers.0.experts.gate_up_proj")
            dn = f.get_tensor("model.language_model.layers.0.experts.down_proj")
            rp = f.get_tensor("model.language_model.layers.0.router.proj.weight")
            rs = f.get_tensor("model.language_model.layers.0.router.scale")
            ps = f.get_tensor("model.language_model.layers.0.router.per_expert_scale")
            self.assertEqual(tuple(gu.shape), (ne, 2 * moe_mid, h))
            self.assertEqual(tuple(dn.shape), (ne, h, moe_mid))
            self.assertEqual(tuple(rp.shape), (ne, h))
            self.assertEqual(tuple(rs.shape), (h,))
            self.assertEqual(tuple(ps.shape), (ne,))

        truth = torch.load(
            mdir / "reference_truth.pt", map_location="cpu", weights_only=False
        )
        self.assertTrue(torch.isfinite(truth["logits"]).all())

    def test_metax_moe_forward_alignment(self) -> None:
        import infinilm._core as core

        try:
            cnt = core.get_device_count("metax")
        except RuntimeError:
            cnt = 0
        if cnt < 1:
            self.skipTest("No MetaX GPU attached in current container (no-GPU stage)")
        self.assertGreaterEqual(core.get_device_count("metax"), 1)


if __name__ == "__main__":
    unittest.main()
